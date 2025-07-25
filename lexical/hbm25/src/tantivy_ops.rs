#![allow(dead_code)]
#![allow(unused_imports)]
#![allow(unused_variables)]
#![allow(unused_assignments)]
#![allow(unused_mut)]

use my_bm25_lib::{search_index, create_root_index, verify_index, merge_segments, merge_index_segments};
use tantivy::Result;
use tantivy::ReloadPolicy;
use tantivy::collector::{Count, TopDocs};
use tantivy::query::{BooleanQuery, TermQuery, Occur, QueryParser, PhraseQuery};
use tantivy::schema::*;
use tantivy::tokenizer::*;
use tantivy::{Index, Score, Searcher, Document};
use tantivy::directory::MmapDirectory;
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, Write};
use rand::seq::SliceRandom;
use rand::Rng;
use std::time::{Instant, Duration};
use std::sync::{Arc, Mutex, Barrier};
use std::thread;
use std::fs;
use std::path::PathBuf;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::RowAccessor;
use rayon::prelude::*;
use once_cell::sync::OnceCell;
use tantivy::schema::Schema;
use rayon::ThreadPoolBuilder;
use tantivy::query::AllQuery;
use crossbeam::channel;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
struct IndexData {
    index: Option<Index>,
    searcher: Option<Searcher>,
    schema: Option<Schema>,
}

static GLOBAL_INDEX_DATA: OnceCell<Vec<IndexData>> = OnceCell::new();

fn load_indexes(num_indexes: usize, leaf_index_path_prefix: &str) -> tantivy::Result<()> {
    let mut index_data_vec = Vec::with_capacity(num_indexes);

    println!("NI {}", num_indexes);

    for i in 0..num_indexes {
        let index_path = format!("{}{}", leaf_index_path_prefix, i);
        #[cfg(debug_assertions)]
        println!("Storing: {}", index_path);
        let index = match Index::open_in_dir(&index_path) {
            Ok(idx) => idx,
            Err(e) => {
                println!("Error opening index: {:?}", e);
                index_data_vec.push(IndexData {
                    index: None,
                    searcher: None,
                    schema: None
                });
                continue;
            }
        };

        let reader = match index.reader() {
            Ok(reader) => reader,
            Err(e) => {
                println!("Error creating reader: {:?}", e);
                index_data_vec.push(IndexData {
                    index: None,
                    searcher: None,
                    schema: None
                });
                continue;
            }
        };

        let searcher = reader.searcher();
        let schema = index.schema();

        index_data_vec.push(IndexData {
            index: Some(index),
            searcher: Some(searcher),
            schema: Some(schema)
        });
    }

    GLOBAL_INDEX_DATA.set(index_data_vec).unwrap();
    println!("Completed {}", num_indexes);

    Ok(())
}



fn read_vocabulary(file_path: &str) -> io::Result<Vec<String>> {
    let file = File::open(file_path)?;
    let reader = io::BufReader::new(file);
    let mut vocabulary = Vec::new();

    for line in reader.lines() {
        let word = line?;
        vocabulary.push(word);
    }

    Ok(vocabulary)
}

fn generate_words(vocabulary: &[String], num_words: i32) -> String {
    let mut rng = rand::thread_rng();
    let words: Vec<&str> = vocabulary.choose_multiple(&mut rng, num_words as usize).map(|s| s.as_str()).collect();
    words.join(" ")
}

fn read_chunks<F>(file_path: &str, mut callback: F)
where
    F: FnMut(String) -> bool,
{
    let file = File::open(file_path).expect("Unable to open file");

    let reader = SerializedFileReader::new(file).expect("Failed to create SerializedFileReader");
    let row_iter = reader.get_row_iter(None).expect("Failed to get row iterator");

    let metadata = reader.metadata();
    let schema = metadata.file_metadata().schema_descr();

    /*let target_column = "query";
    let column_index = schema
        .columns()
        .iter()
        .position(|c| c.name() == target_column)
        .expect("Column not found");*/

    for row_result in row_iter {
        let row = row_result.expect("Error reading row");
        if let Ok(chunk) = row.get_string(0) {
            if !callback(chunk.to_string()) {
                break;
            }
        }
    }

}

fn get_sorted_parquet_files(directory: &str) -> Vec<PathBuf> {
        fs::read_dir(directory)
        .expect("Failed to read directory")
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.extension().and_then(|s| s.to_str()) == Some("parquet"))
        .collect()
}

fn read_query(parquet_directory: &str, limit: usize) -> Vec<String> {
    let parquet_files = get_sorted_parquet_files(parquet_directory);
    let mut chunks: Vec<String> = Vec::new();

    for path in parquet_files {
        let file_path = path.to_str().unwrap();
        read_chunks(file_path, |chunk_value| {
            chunks.push(chunk_value.to_string());
            chunks.len() < limit
        });

        if chunks.len() >= limit {
            break;
        }
    }

    chunks
}

fn generate_query(vocabulary: &[String], num_words: i32) -> Vec<String> {

    let mut query = Vec::new();
    let _query_term_ix: Vec<usize> = (0..num_words)
        .map(|_| rand::thread_rng().gen_range(0..=20679))
        .collect();

    for i in _query_term_ix {
        query.push(vocabulary[i].clone())
    }

    //let term_vec = vec!["vector", "cosine", "database", "distance", "similarity", "score", "embedding", "entropy"];
    //let term_vec = vec!["crystal", "electron", "spectrum", "dimer", "scattering"];
    //let term_vec = vec!["antisymmetric", "manifolds", "noncommutativity", "sulfur", "topology", "particle", "fermion", "temporal"];
    //let term_vec = vec!["quantum", "computing", "temperature", "execution", "qbit", "memory", "charge"];
    //let term_vec = vec!["storage", "tier", "cache", "hit", "bandwidth", "parallel", "channel", "data"];
    //let term_vec = vec!["gordonville"];
    /*for (ix, term) in term_vec.iter().enumerate() {
        if ix >= num_words as usize {
            break;
        }
        query.push(term.to_string().clone());
    }*/

    query
}

fn create_boolean_query(terms: Vec<String>, body_field: tantivy::schema::Field, mut custom_es: TextAnalyzer) -> Result<(BooleanQuery, usize)> {
    let mut token_texts: Vec<String> = Vec::new();
    let terms_cat = terms.join(" ");
    let terms_str = terms_cat.as_str();
    let mut token_stream = custom_es.token_stream(terms_str);

    while token_stream.advance() {
        let token = token_stream.token();
        token_texts.push(token.text.clone());
    }

    //println!("Q {:?}", token_texts);

    let term_queries: Vec<(Occur, Box<dyn tantivy::query::Query>)> = token_texts.iter().map(|term| {
        (Occur::Should, Box::new(
            TermQuery::new(Term::from_field_text(body_field, term), tantivy::schema::IndexRecordOption::WithFreqs)
        ) as Box<dyn tantivy::query::Query>)
    }).collect();

    Ok((BooleanQuery::new(term_queries), token_texts.len()))
}

fn create_phrase_query(terms: Vec<String>, body_field: tantivy::schema::Field) -> PhraseQuery {
    let term_tuples: Vec<Term> = terms.into_iter().map(
        |term| Term::from_field_text(body_field, &term)).collect();
    PhraseQuery::new(term_tuples)
}

fn search_generated_terms_fi(leaf_index_path_prefix: &str, terms: Vec<String>, per_clu: usize)
    -> Result<(Duration, Vec<i64>, Vec<Score>)> {
    let mut doc_id_vec: Vec<i64> = Vec::new();
    let mut score_vec: Vec<Score> = Vec::new();
    let mut file = OpenOptions::new()
        .append(true)
        .create(true)
        .open("test-fi.out")?;
    
    //let search_query = generate_words(&vocabulary, num_terms);

    let custom_es = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(RemoveLongFilter::limit(40))
        .filter(LowerCaser)
        //.filter(AlphaNumOnlyFilter)
        .filter(StopWordFilter::new(Language::English).unwrap())
        .filter(Stemmer::new(Language::English))
        .build();

    let index_path = format!("{}", leaf_index_path_prefix);
    let mut index = Index::open_in_dir(&index_path)?;

    index.set_default_multithread_executor()?;
    index.tokenizers().register("custom_es", custom_es.clone());
    let schema = index.schema();
    let body_field = schema.get_field("body").unwrap();
    let doc_id_field = schema.get_field("doc_id").unwrap();
    let query_field = schema.get_field("query").unwrap();

    //let (query, _) = create_boolean_query(terms.clone(), body_field, custom_es.clone())?;

    //let query = create_phrase_query(terms, body_field);

    let query_parser = QueryParser::for_index(&index, vec![body_field]);
    let query = match query_parser.parse_query(&terms.join(" ")) {
        Ok(q) => q,
        Err(e) => {
            println!("Error parsing query");
            Box::new(AllQuery)
        }
    };

    /*let term = Term::from_field_text(body_field, "storage");
    let query = TermQuery::new(term, IndexRecordOption::WithFreqs);*/
    let reader = index.reader()?;
    let searcher = reader.searcher();

    //println!("FI ND: {}", searcher.num_docs());
 
    let start = Instant::now();
    let (doc_freq, top_docs) = searcher.search(&query, &(Count, TopDocs::with_limit(per_clu)))?;

    for (score, doc_address) in top_docs {
        let retrieved_doc: TantivyDocument = searcher.doc(doc_address)?;

        if let Some(field_value) = retrieved_doc.get_first(doc_id_field) {
            if let Some(_doc_id) = field_value.as_i64() {
                //println!("Doc ID: {} BM25 score: {}", _doc_id, score);
                doc_id_vec.push(_doc_id);
                score_vec.push(score);
            }
        }

        /*if let Some(field_value) = retrieved_doc.get_first(body_field) {
            if let Some(text) = field_value.as_str() {
                //let _ = file.write_all(text.as_bytes());
            }
        }

        if let Some(field_value) = retrieved_doc.get_first(query_field) {
            if let Some(query) = field_value.as_str() {
                if terms.join(" ") == query {
                    //println!("FI query match: \"{}\"", terms.join(" "));
                    //doc_id_vec.push(1);
                }
            }
        }*/
    }

    let duration = start.elapsed();
    println!("FI: Time elapsed in search: {:?}", duration);

    Ok((duration, doc_id_vec, score_vec))
}

fn reciprocal_rank_fusion(
    list1: Vec<i64>,
    list2: Vec<i64>,
    k: usize,
    top_n: usize,
) -> Vec<i64> {

    let mut scores: HashMap<i64, f64> = HashMap::new();

    for (rank, doc_id) in list1.iter().enumerate() {
        let score = 1.0 / (k as f64 + (rank + 1) as f64);
        *scores.entry(*doc_id).or_insert(0.0) += score;
    }
    for (rank, doc_id) in list2.iter().enumerate() {
        let score = 1.0 / (k as f64 + (rank + 1) as f64);
        *scores.entry(*doc_id).or_insert(0.0) += score;
    }

    let mut scored_docs: Vec<(i64, f64)> = scores.into_iter().collect();
    scored_docs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    scored_docs.into_iter().take(top_n).map(|(doc_id, _)| doc_id).collect()
}

fn search_generated_terms_hi(root_index_path: &str, leaf_index_path_prefix: &str, terms: Vec<String>,
    top_k_clu: usize, per_clu: usize)
    -> Result<(Duration, Vec<i64>, Vec<Score>)> {

    //let times = Mutex::new(Vec::new());
    let mut duration: Duration = Duration::new(0, 0);
    let mut e2e_duration: Duration = Duration::new(0, 0);
    let mut file = OpenOptions::new()
        .append(true)
        .create(true)
        .open("test-hi.out")?;

    let custom_es = TextAnalyzer::builder(SimpleTokenizer::default())
         .filter(RemoveLongFilter::limit(40))
        .filter(LowerCaser)
        //.filter(AlphaNumOnlyFilter)
        .filter(StopWordFilter::new(Language::English).unwrap())
        .filter(Stemmer::new(Language::English))
        .build();

    let index_path = format!("{}", root_index_path);
    let mut index = Index::open_in_dir(index_path)?;

    index.set_default_multithread_executor()?;
    index.tokenizers().register("custom_es", custom_es.clone());
    let schema = index.schema();
    let body_field = schema.get_field("body").unwrap();

    let (query, _) = create_boolean_query(terms.clone(), body_field, custom_es.clone())?;
    /*let query_parser = QueryParser::for_index(&index, vec![body_field]);
    let query = match query_parser.parse_query(&terms.join(" ")) {
        Ok(q) => q,
        Err(e) => {
            println!("Error parsing query");
            Box::new(AllQuery)
        }
    };*/

    let doc_ids = search_index(root_index_path, &query, top_k_clu)?;
    let root_start = Instant::now();
    //let doc_ids2 = search_index("/ssd/umesh/indexes/xroot_index5", &query, top_k_clu)?;
    //duration += root_start.elapsed();
    //let doc_ids = reciprocal_rank_fusion(doc_ids1, doc_ids2, 60, top_k_clu);

    //println!("Doc IDs: {:?}", doc_ids);

    if doc_ids.is_empty() {
        return Ok((Duration::new(0, 0), Vec::new(), Vec::new()));
    }

    let barrier = Arc::new(Barrier::new(doc_ids.len()));
    let mut total_num_docs = 0;

    //for k in 0..doc_ids.len() {
    let results: Result<Vec<(Vec<i64>, Vec<Score>)>> =
        doc_ids.into_par_iter().map_init(|| barrier.clone(), |barrier, idx| {
        let mut doc_id_vec = Vec::new();
        let mut score_vec = Vec::new();
        let (Some(index), Some(searcher), Some(schema)) = (match GLOBAL_INDEX_DATA.get() {
            Some(index_data_vec) => {
                let index_data: &IndexData = &index_data_vec[idx as usize];
                (&index_data.index, &index_data.searcher, &index_data.schema)
            }
            None => {
                panic!("Error");
            }
        }) else {
                panic!("Error");
        };

        /*let index_path = format!("{}{}", leaf_index_path_prefix, idx);
        let mut index = Index::open_in_dir(&index_path)?;

        let reader = index.reader()?;
        let searcher = reader.searcher();
        let schema = index.schema();*/

        index.tokenizers().register("custom_es", custom_es.clone());

        let num_docs = searcher.num_docs();

        let body_field = schema.get_field("body").unwrap();
        let doc_id_field = schema.get_field("doc_id").unwrap();
        let query_field = schema.get_field("query").unwrap();

        let num_terms = match create_boolean_query(terms.clone(), body_field, custom_es.clone()) {
            Ok((_, num_terms)) => num_terms,
            Err(e) => {
                eprintln!("Failed to create boolean query: {}", e);
                return Err(e);
            }
        };

        /*barrier.wait();
        let start = Instant::now();*/

        let query_parser = QueryParser::for_index(&index, vec![body_field]);
        let query = match query_parser.parse_query(&terms.join(" ")) {
            Ok(q) => q,
            Err(e) => {
                Box::new(AllQuery)
            }
        };

        //total_num_docs += num_docs;
        //println!("HI, IN: {} ND: {}", idx, num_docs);

        let (doc_freq, top_docs) = match searcher.search(&query, &(Count, TopDocs::with_limit(per_clu))) {
            Ok((doc_freq, top_docs)) => (doc_freq, top_docs),
            Err(e) => {
                eprintln!("Search failed: {}", e);
                return Err(e);
            }
        };

        let x = (num_docs as f32 - (doc_freq / num_terms) as f32 + 0.5)
            / ((doc_freq / num_terms) as f32 + 0.5);
        let idf = (1.0 + x).ln();

        /*let end = Instant::now();
        barrier.wait();
        let mut times_lock = times.lock().unwrap();
        times_lock.push((start, end));*/

        //println!("HI[{}] ND: {} Time {:?}", doc_ids[k], num_docs, end - start);


        for (score, doc_address) in top_docs {
            let retrieved_doc: TantivyDocument = match searcher.doc(doc_address) {
                Ok(retrieved_doc) => retrieved_doc,
                Err(e) => {
                    eprintln!("Cannot retrieve doc: {}", e);
                    return Err(e);
                }
            };

            if let Some(field_value) = retrieved_doc.get_first(doc_id_field) {
                if let Some(_doc_id) = field_value.as_i64() {
                    //println!("HI: IN {} Doc ID: {}, BM25 Score: {}", idx, _doc_id, score / idf);
                    doc_id_vec.push(_doc_id);
                    score_vec.push(score / idf);
                }
            }

            
            /*if let Some(field_value) = retrieved_doc.get_first(body_field) {
                if let Some(text) = field_value.as_str() {
                    //let _ = file.write_all(text.as_bytes());
                }
            }

            if let Some(field_value) = retrieved_doc.get_first(query_field) {
                if let Some(query) = field_value.as_str() {
                    if terms.join(" ") == query {
                        //doc_id_vec.lock().unwrap().push(1);
                        #[cfg(debug_assertions)]
                        println!("Query [Mat] \"{}\"", terms.join(" "));
                        //#[cfg(debug_assertions)]
                        //println!("HI query match in cluster {}", index_path);
                    }
                }
            }*/

        }

        /*duration += start.elapsed();

    }*/

        Ok((doc_id_vec, score_vec))
    }).collect();

    e2e_duration += root_start.elapsed();

    let final_doc_ids: Vec<i64> = results.clone().unwrap().iter().flat_map(|(d, _)| d.clone()).collect();
    let final_scores: Vec<f32> = results.clone().unwrap().iter().flat_map(|(_, s)| s.clone()).collect();

    /*let times = times.into_inner().unwrap();
    let smallest_start = times.iter().map(|(s, _)| *s).min().unwrap();
    let mut ends: Vec<_> = times.iter().map(|(_, e)| *e).collect();
    ends.sort_by(|a, b| b.cmp(a));
    let largest_end = ends.get(0).cloned().unwrap();
    let l2_duration = largest_end.duration_since(smallest_start);
    duration += l2_duration;*/

    println!("HI: Time elapsed in search: {:?} ", e2e_duration);
    Ok((e2e_duration, final_doc_ids, final_scores))
}

fn search_multiple_queries_fi(leaf_index_path_prefix: &str,
    query_vec: Vec<Vec<String>>, num_processes: usize, top_k: usize) -> Result<Duration> {
    let mut handles = vec![];
    let durations = Arc::new(Mutex::new(Vec::new()));

    for ix in 0..num_processes {
        let leaf_index_path_prefix = leaf_index_path_prefix.to_string();
        let durations = Arc::clone(&durations);
        let terms_clone = query_vec[ix].clone();
        let handle = thread::spawn(move || {
            match search_generated_terms_fi(&leaf_index_path_prefix, terms_clone, top_k) {
                Ok((duration, _, _)) => {
                    let mut durations = durations.lock().unwrap();
                    durations.push(duration);
                }
                Err(e) => {
                    eprintln!("Error: {:?}", e);
                }
            }
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }

    let durations = durations.lock().unwrap();
    let total_duration: Duration = durations.iter().sum();
    let average_duration = total_duration / (durations.len() as u32);

    /*println!("FI: Average latency: {:?} Throughtput {:.2}",
        average_duration, num_processes as f32 * 1000.0 / average_duration.as_millis() as f32);*/

    Ok(average_duration)
}

fn search_multiple_queries_hi(root_index_path: &str, leaf_index_path_prefix: &str,
    query_vec: Vec<Vec<String>>, num_processes: usize, top_k_clu: usize, per_clu: usize)
    -> Result<Duration> {
    let mut handles = vec![];
    let durations = Arc::new(Mutex::new(Vec::new()));

    for ix in 0..num_processes {
        let root_index_path = root_index_path.to_string();
        let leaf_index_path_prefix = leaf_index_path_prefix.to_string();
        let durations = Arc::clone(&durations);
        let terms_clone = query_vec[ix].clone();
        let handle = thread::spawn(move || {
            match search_generated_terms_hi(&root_index_path,
                &leaf_index_path_prefix, terms_clone, top_k_clu, per_clu) {
                Ok((duration, _, _)) => {
                    let mut durations = durations.lock().unwrap();
                    durations.push(duration);
                }
                Err(e) => {
                    eprintln!("Error: {:?}", e);
                }
            }
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }

    let durations = durations.lock().unwrap();
    let total_duration: Duration = durations.iter().sum();
    let average_duration = total_duration / (durations.len() as u32);

    /*println!("HI: Average latency: {:?} Throughtput {:.2}",
        average_duration, num_processes as f32 * 1000.0 / average_duration.as_millis() as f32);*/

    Ok(average_duration)
}


struct Averages {
    hi_avg_all: f64,
    fi_avg_all: f64,
    count_fi: f64,
    count_hi: f64,
    hi_vec: Vec<f64>,
    fi_vec: Vec<f64>,
}

impl Averages {
    fn new() -> Self {
        Self { 
            fi_avg_all: 0.0,
            hi_avg_all: 0.0,
            count_fi: 0.0,
            count_hi: 0.0,
            hi_vec: Vec::new(),
            fi_vec: Vec::new(),
        }
    }

    fn median(a: Vec<f64>, b: Vec<f64>) -> Option<f64> {
        let mut data: Vec<f64> = a.iter()
            .zip(b.iter())
            .map(|(x, y)| x / y)
            .collect();

        let len = data.len();
        if len == 0 {
            return None;
        }
        data.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mid = len / 2;
        let result = if len % 2 == 1 {
            Some(data[mid])
        } else {
            Some((data[mid - 1] + data[mid]) / 2.0)
        };
        result
    }

    fn print_stats(&self) {
        let result = Self::median(self.hi_vec.clone(), self.fi_vec.clone());
        print!("Accuracy => Avg: {:.3} | ", self.hi_avg_all / self.fi_avg_all);
        match result {
            Some(median) => print!("Median: {:.3} | ", median),
            None => print!("Median: N/A | "),
        }
        println!("Count {} | ", self.count_hi);
    }

    fn print_averages(&self) {
        print!("Accuracy: {:.3} ", self.hi_avg_all);
        println!("Count {} | ", self.count_hi);
    }

    fn update_fi_avg(&mut self, fi: f64) {
        self.fi_vec.push(fi);
        self.fi_avg_all = (self.fi_avg_all * self.count_fi + fi) / (self.count_fi + 1.0);
        self.count_fi += 1.0;
    }

    fn update_hi_avg(&mut self, hi: f64) {
        self.hi_vec.push(hi);
        self.hi_avg_all = (self.hi_avg_all * self.count_hi + hi) / (self.count_hi + 1.0);
        self.count_hi += 1.0;
    }
}

fn calculate_score(ground_truth: Vec<i64>, retrieved: Vec<i64>, fi_score: Vec<Score>, hi_score: Vec<Score>, avg: &mut Averages,
    lim: usize) {
    let mut present = 0;
    //let mut hi_sum: f64 =  0.0;
    let mut hi_score_vec: Vec<f64> = Vec::new();

    if retrieved.len() == 0 {
        return;
    }

    let mut zip_vec:Vec<_> = retrieved.iter().zip(hi_score.iter()).collect();
    zip_vec.sort_by(|(_, a), (_, b)| b.partial_cmp(a).unwrap());
    let (retrieved_vec, hi_score_sorted): (Vec<i64>, Vec<f64>) = zip_vec.into_iter().map(|(a, b)| (*a as i64, *b as f64)).unzip();

    for (i, doc_id) in retrieved_vec.iter().enumerate() {
        /*if i >= lim {
            break;
        }*/
        if let Some(ix) = ground_truth.iter().position(|&x| x == *doc_id) {
            hi_score_vec.push(fi_score[ix] as f64);
            println!("[{}] HI[{}=>{}] HI {:.3} {} FI {}",
                *doc_id, i, ix, hi_score_sorted[present], fi_score[ix], fi_score[present]);
            present += 1;
        } /*else {
            present += 1;
            let last = ground_truth.len() - 1;
            hi_sum += fi_score[last] as f64;
        }*/
    }

    //lim = present;
    println!("Fraction Found: {}/{}", present, retrieved.len());

    //hi_score_vec.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    /*let ratio_vec: Vec<f64> = hi_score_vec.iter()
        .zip(fi_score.iter())
        .map(|(x, y)| *x as f64 / *y as f64)
        .take(lim)
        .collect();*/

    let hi_sum: f64 = hi_score_vec.iter().take(present).sum();
    let fi_sum: f64 = fi_score.iter().take(present).map(|&x| x as f64).sum();

    let hi_avg: f64 = hi_sum / present as f64;
    let fi_avg: f64 = fi_sum / present as f64;
    println!("Ratio: {:.3}", hi_avg / fi_avg);

    if present >= (lim * 3 / 4) as usize {
        avg.update_fi_avg(fi_avg);
        avg.update_hi_avg(hi_avg);
    }
}

fn calculate_recall(ground_truth: Vec<i64>, retrieved: Vec<i64>,
    fi_score: Vec<Score>, _hi_score: Vec<Score>, avg: &mut Averages) {
    let mut present = 0;

    if retrieved.len() == 0 {
        return;
    }

    for (_, doc_id) in retrieved.iter().enumerate() {
        if let Some(ix) = ground_truth.iter().position(|&x| x == *doc_id) {
            present += 1;
        }
    }

    avg.update_fi_avg(present as f64 * 100.0 / ground_truth.len() as f64);
    avg.update_hi_avg(present as f64 * 100.0 / ground_truth.len() as f64);
    avg.print_averages();
}

fn main() -> Result<()> {
    let vocab_path = "./vocab.txt";
    let fi_leaf = format!("/ssd/umesh/indexes/vtantivy_index_0");
    let hi_path = format!("/ssd/umesh/indexes/x");

    let hi_root = format!("{}root_index9", hi_path);
    let hi_leaf = format!("{}tantivy_index_", hi_path);

    let top_k_clu = 40;
    let per_clu = 10;

    /* START: Do not change for 1K Clusters */
    let num_clusters = 1000;
    let per_clu_terms = 200000;
    /* END: Do not change for 1K Clusters */

    let num_queries = 16;
    let skip_q = 0;
    let top_k = 10;

    /*ThreadPoolBuilder::new()
        .num_threads(40)
        .build_global()
        .unwrap();*/

    match create_root_index(&hi_leaf, &hi_root, num_clusters, per_clu_terms) {
        Ok(_) => {
            println!("Created root index");
        } Err(e) => {
            println!("Error: {}", e);
        }
    }

    let _ = load_indexes(num_clusters, &hi_leaf);

    /* Single query search */

    let vocabulary = read_vocabulary(vocab_path)?;

    let mut avg_fi_duration = Duration::new(0, 0);
    let mut avg_hi_duration = Duration::new(0, 0);

    for nt in [8] {
        let mut avg = Averages::new();

        println!("Number of terms: {}", nt);

        let queries = read_query("/ssd/umesh/msmacro2", num_queries);
        let mut ix = 0;
        for query in queries.iter().skip(skip_q) {
            let terms = query.split_whitespace().map(String::from).collect::<Vec<String>>();
            if terms.len() < nt as usize {
                continue;
            }
            //let terms = generate_query(&vocabulary, nt);

            println!("Query [{}] {:?}", ix, terms.join(" "));

            let (fi_duration, hi_result, hi_score)
                = search_generated_terms_hi(&hi_root, &hi_leaf, terms.clone(), top_k_clu, per_clu)?;
            avg_hi_duration += fi_duration;

            //thread::sleep(Duration::from_secs(10));
            ix += 1;
        }

        println!("FI: Average duration: {:?}, HI: Average duration: {:?}",
            avg_fi_duration.as_millis() as f32 / ix as f32,
            avg_hi_duration.as_millis() as f32 / ix as f32);


        /*let q = vec!["average".to_string(), "price".to_string(), "eye".to_string(),
            "exam".to_string(), "contact".to_string(), "fitting".to_string(), "insurance".to_string()];
        search_generated_terms_hi(&hi_root, &hi_leaf, q.clone())?;*/
    }

    /*---- Search multiple queries ----*/

    /*let num_processes = 64;
    let nt = 16;
    let iter = 4;

    let queries = read_query("/ssd/umesh/msmacro2", num_queries);
    let vocabulary = read_vocabulary(vocab_path)?;

    let mut fi_duration_avg = Duration::new(0, 0);
    let mut hi_duration_avg = Duration::new(0, 0);
    let mut fi_thr_avg = 0.0;
    let mut hi_thr_avg = 0.0;

    for i in 0..iter {
        let mut query_vec: Vec<Vec<String>> = Vec::new();
        let mut ix = 0;

        for query in queries.iter().skip(skip_q) {
                //let terms = query.split_whitespace().map(String::from).collect::<Vec<String>>();
                let terms = generate_query(&vocabulary, nt);
                query_vec.push(terms);
                ix += 1;
                if ix > num_processes {
                    break;
                }
        }

        if i == 0 {
            println!("Starting...");
            thread::sleep(Duration::from_secs(30));
        } else {
            thread::sleep(Duration::from_secs(35));
        }
        println!("...");
        let fi_begin = Instant::now();
        let average_duration = search_multiple_queries_fi(&fi_leaf.to_string(), query_vec.clone(),
            num_processes, top_k)?;
        let fi_duration = fi_begin.elapsed();
        let fi_thr = 1000.0 * num_processes as f32 / (fi_duration.as_millis() as f32);
        println!("FI: End to end time: {:?} Thr: {:.3}", fi_duration, fi_thr);
        fi_duration_avg += fi_duration;
        fi_thr_avg += 1000.0 * num_processes as f32 / (fi_duration.as_millis() as f32);

        let hi_begin = Instant::now();
        let average_duration = search_multiple_queries_hi(&hi_root, &hi_leaf, query_vec.clone(),
            num_processes, top_k_clu, per_clu)?;
        let hi_duration = hi_begin.elapsed();
        let hi_thr = 1000.0 * num_processes as f32 / (hi_duration.as_millis() as f32);
        println!("HI: End to end time: {:?} Thr: {:.3}", hi_duration, hi_thr);
        hi_duration_avg += hi_duration;
        hi_thr_avg += 1000.0 * num_processes as f32 / (hi_duration.as_millis() as f32);
        println!("---------------------------------");
    }

    println!("FI: Average end to end time: {:?} Throughput: {:.3}",
        fi_duration_avg / iter as u32, fi_thr_avg / iter as f32);
    println!("HI: Average end to end time: {:?} Throughput: {:.3}",
        hi_duration_avg / iter as u32, hi_thr_avg / iter as f32);*/

    Ok(())
}
