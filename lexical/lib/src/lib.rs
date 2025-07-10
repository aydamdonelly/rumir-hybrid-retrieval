#![allow(unused_variables)]
#![allow(unused_assignments)]
#![allow(dead_code)]
#![allow(unused_imports)]
#![allow(unused_mut)]

extern crate tantivy;
extern crate rayon;
use tantivy::schema::*;
use tantivy::{doc, Index, Term, Score};
use tantivy::query::{TermQuery, Query};
use tantivy::collector::{Count, TopDocs};
use tantivy::schema::{Schema, IndexRecordOption, TextFieldIndexing};
use tantivy::Result;
use tantivy::merge_policy::LogMergePolicy;
use tantivy::indexer::IndexWriter;
use tantivy::index::SegmentId;
use tantivy::tokenizer::*;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use rayon::prelude::*;
use std::fs::create_dir_all;
use std::fs::{File, OpenOptions};
use std::io::Write;
use tantivy::postings::Postings;
use tantivy::{DocSet, TERMINATED};

pub fn verify_index(index_path: &str) -> tantivy::Result<()> {
    let index_path = Path::new(index_path);
    let index = Index::open_in_dir(index_path)?;
    let reader = index.reader()?;
    let searcher = reader.searcher();
    let schema = index.schema();

    let num_docs = searcher.num_docs();
    println!("Number of documents: {}", num_docs);

    let num_segments = searcher.segment_readers().len();
    println!("Number of segments: {}", num_segments);

    let mut term_count = 0;
    for (field, field_entry) in schema.fields() {
        if let FieldType::Str(_) = field_entry.field_type() {
            for segment_reader in searcher.segment_readers() {
                let inverted_index = segment_reader.inverted_index(field)?;
                let mut term_stream = inverted_index.terms().stream()?;
                while term_stream.next().is_some() {
                    term_count += 1;
                }
            }
        }
        println!("Number of terms: {} for field {}", term_count, field_entry.name());
        term_count = 0;
    }

    Ok(())
}

pub fn merge_segments(index_path: &str) -> tantivy::Result<()> {
    let index_path = Path::new(index_path);
    let index = Index::open_in_dir(index_path)?;
    let mut index_writer: IndexWriter = index.writer(100_000_000)?;

    let merge_policy = LogMergePolicy::default();
    index_writer.set_merge_policy(Box::new(merge_policy));

    let searchable_segments = index.searchable_segments()?;
    let segment_ids: Vec<SegmentId> = searchable_segments.iter().map(|segment| segment.id()).collect();
    let merge_future = index_writer.merge(&segment_ids);
    merge_future.wait()?;

    index_writer.wait_merging_threads()?;

    Ok(())
}

pub fn search_index(index_path: &str, boolean_query: &dyn Query, top_k: usize) -> tantivy::Result<Vec<i64>> {
    let mut file = OpenOptions::new()
        .append(true)
        .create(true)
        .open("meta-hi.out")?;
    let index_path = Path::new(index_path);
    let index = Index::open_in_dir(index_path)?;
    let reader = index.reader()?;
    let searcher = reader.searcher();
    let schema = index.schema();
    let doc_id_field = schema.get_field("doc_id").unwrap();
    let body_field = schema.get_field("body").unwrap();
    let num_docs_field = schema.get_field("num_docs").unwrap();

    let (doc_freq, top_docs) = searcher.search(boolean_query, &(Count, TopDocs::with_limit(35000)))?;

    //println!("RND: {}", searcher.num_docs());
    /*let root_num_docs = searcher.num_docs();
    let x = (root_num_docs as f32 - doc_freq as f32 + 0.5) / (doc_freq as f32 + 0.5);
    let idf = (1.0 + x).ln();*/

    let mut doc_ids: Vec<i64> = Vec::new();

    let mut score_map: HashMap<i64, f32> = HashMap::new();

    for (_score, doc_address) in top_docs {
        let retrieved_doc: TantivyDocument = searcher.doc(doc_address)?;
        if let Some(doc_id) = retrieved_doc.get_first(doc_id_field) {
            if let Some(doc_id_value) = doc_id.as_i64() {
                let entry = score_map.entry(doc_id_value).or_insert(0.0);
                    //println!("ID {} DF {} Score {} Score2 {}", doc_id_value, doc_freq, *entry, *entry + _score);
                    *entry += _score;
            }
        }
    }

    let mut sorted_doc_ids: Vec<(i64, f32)> = score_map.into_iter().collect();
    sorted_doc_ids.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    doc_ids = sorted_doc_ids.iter().take(top_k).map(|(doc_id, _score)| *doc_id).collect();

    /*println!("-------Search--------");
    for (doc_id, score) in sorted_doc_ids.iter().take(25) {
        println!("ID: {}, Score: {}", doc_id, score);
    }*/

    /*let trm = Term::from_field_text(body_field, "eye");
    println!("Freq: {}", searcher.doc_freq(&trm).unwrap());*/


    /*for (_score, doc_address) in top_docs {
        let retrieved_doc: TantivyDocument = searcher.doc(doc_address)?;
        if let Some(doc_id) = retrieved_doc.get_first(doc_id_field) {
            if let Some(doc_id_value) = doc_id.as_i64() {
                //println!("ID: {} Score: {}", doc_id_value, _score);
                doc_ids.push(doc_id_value);
            }
        }

        /*if let Some(field_value) = retrieved_doc.get_first(body_field) {
            if let Some(text) = field_value.as_str() {
                let _ = file.write_all(text.as_bytes());
            }
        }*/
    }*/
    Ok(doc_ids)
}

pub fn merge_index_segments(leaf_index_prefix: &str, num_indexes: usize) -> Result<()> {
    (0..num_indexes).collect::<Vec<_>>().chunks(100).collect::<Vec<_>>().into_par_iter().try_for_each(|chunk| {
        chunk.iter().try_for_each(|&i| {
            let index_path = format!("{}{}", leaf_index_prefix, i);
            merge_segments(&index_path)?;
            verify_index(&index_path)?;
            Ok(())
        })
    })
}

pub fn create_root_index(leaf_index_prefix: &str, root_index_path: &str, num_indexes: usize, num_terms: usize) -> tantivy::Result<()> {
    let root_index_path = Path::new(root_index_path);

    if !root_index_path.exists() {
        create_dir_all(&root_index_path)?;
    }

    let text_field_options = TextFieldIndexing::default().
        //set_tokenizer("custom_es").
        set_index_option(IndexRecordOption::WithFreqs);
    let text_options = TextOptions::default().set_indexing_options(text_field_options);

    let mut schema_builder = Schema::builder();
    let body = schema_builder.add_text_field("body", text_options);
    let doc_id = schema_builder.add_i64_field("doc_id", STORED);
    let num_docs = schema_builder.add_i64_field("num_docs", STORED);
    let schema = schema_builder.build();

    let root_index = Index::create_in_dir(&root_index_path, schema.clone())?;
    /*let custom_es = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(RemoveLongFilter::limit(40))
        .filter(LowerCaser)
        .filter(AlphaNumOnlyFilter)
        .filter(StopWordFilter::new(Language::English).unwrap())
        .filter(Stemmer::new(Language::English))
        .build();
    root_index.tokenizers().register("custom_es", custom_es);*/

    let mut root_index_writer = root_index.writer(100_000_000)?;

    let mut merge_policy = LogMergePolicy::default();
    merge_policy.set_max_docs_before_merge(10_000);
    root_index_writer.set_merge_policy(Box::new(merge_policy));

    let chunk_size = 10;
    let factor: usize = 1;
    let slice_size = 100_000_000;

    for chunk in (0..num_indexes).collect::<Vec<_>>().chunks(chunk_size) {
        let results: Vec<Result<(usize, Vec<String>, usize)>> = chunk.into_par_iter().map(|&index_num| {
            let index_path_str = format!("{}{}", leaf_index_prefix, index_num);
            //merge_segments(&index_path_str)?;
            let index_path = Path::new(&index_path_str);
            if !index_path.exists() {
                println!("Index directory {} does not exist. Skipping...", index_path_str);
                return Ok(None);
            }
            let index = Index::open_in_dir(&index_path)?;
            let term_scores = retrieve_and_score_terms(&index, &schema, "body", num_terms, &index_num)?;

            let top_terms: Vec<String> = term_scores.into_iter().flat_map(|(term, score)| {
                let mut score = score.log2().max(1.0).powf(2.0);
                let mut repeat_times = (score.ceil() as usize / factor) as usize;
                std::iter::repeat(term + " ").take(repeat_times).collect::<Vec<_>>()
            }).collect();

            let doc_count = index.reader().unwrap().searcher().num_docs() as usize;


            Ok(Some((index_num, top_terms, doc_count)))
        }).filter_map(|result| match result {
            Ok(Some(value)) => Some(Ok(value)),
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }).collect::<Vec<_>>();


        for result in results {
            match result {
                Ok((index_num, top_terms, doc_count)) => {
                    for slice in top_terms.chunks(slice_size) {
                        let mut concatenated_terms = slice.join(" ");
                        let num_extra_terms = slice_size - slice.len();
                        /*for _ in 0..num_extra_terms {
                            concatenated_terms.push_str(" axbycz ");
                        }*/
                        #[cfg(debug_assertions)]
                        println!("IN {} Num Terms {}", index_num, slice.len());

                        root_index_writer.add_document(doc!(
                                body => concatenated_terms,
                                doc_id => index_num as i64,
                                num_docs => doc_count as i64
                        ))?;
                        root_index_writer.commit()?;
                    }
                }

                Err(e) => {
                    return Err(e);
                }
            }
        }

        println!("Committed top terms for chunk ending with {}{}", leaf_index_prefix, chunk.last().unwrap());
    }

    for index_num in 0..num_indexes {
        let index_path_str = format!("{}{}", leaf_index_prefix, index_num);
        let index_path = Path::new(&index_path_str);
        if !index_path.exists() {
            println!("Index directory {} does not exist. Skipping...", index_path_str);
            continue;
        }
        let index_size = get_directory_size(&index_path)?;
        #[cfg(debug_assertions)]
        println!("Size of {}{}: {:.6} MB", leaf_index_prefix, index_num, index_size as f64 / (1024.0 * 1024.0));
    }

    let root_index_size = get_directory_size(&root_index_path)?;
    #[cfg(debug_assertions)]
    println!("Size of root index: {:.6} MB", root_index_size as f64 / (1024.0 * 1024.0));

    Ok(())
}

fn retrieve_and_score_terms(index: &Index, schema: &Schema, field_name: &str, num_terms: usize, index_num: &usize)
    -> tantivy::Result<HashMap<String, Score>> {
    let field = schema.get_field(field_name).unwrap();
    let reader = index.reader()?;
    let searcher = reader.searcher();

    let term_scores: HashMap<String, Score> = searcher.segment_readers().par_iter().map(|segment_reader| {
        let mut segment_term_scores: HashMap<String, (Score, usize)> = HashMap::new();
        let inverted_index = segment_reader.inverted_index(field).unwrap();
        let mut term_stream = inverted_index.terms().stream().unwrap();

        while let Some((term_bytes, _)) = term_stream.next() {
            let term_text = String::from_utf8(term_bytes.to_vec()).unwrap();
            let term = Term::from_field_text(field, &term_text);
            /*let query = TermQuery::new(term.clone(), IndexRecordOption::Basic);
            let top_docs = searcher.search(&query, &TopDocs::with_limit(100)).unwrap();
            let doc_freq = searcher.doc_freq(&term).unwrap();
            let num_docs = searcher.num_docs();*/
            let mut term_freq = 0;

            if let Ok(Some(mut postings)) = inverted_index.read_postings(&term, IndexRecordOption::WithFreqs) {
                let mut freqs: Vec<i32> = Vec::new();
                while postings.doc() != TERMINATED {
                    //freqs.push(postings.term_freq());
                    term_freq += postings.term_freq();
                    postings.advance();
                }
                /*freqs.sort_unstable_by(|a, b| b.cmp(a));
                let mut top_freqs = freqs.into_iter().take(1).sum();
                term_freq = top_freqs;*/
            } else {
                println!("No postings found for term '{}'", term_text);
            }
            /*let x = ((num_docs - doc_freq) as f32 + 0.5) / (doc_freq as f32 + 0.5);
            let idf = (1.0 + x).ln();
            let score_count = top_docs.len() as usize;*/

            let avg_score: (Score, usize) = (
                //top_docs.iter().map(|(score, _)| score.powf(1.0)).sum::<Score>(),
                //(doc_freq as f32 * 10000.0) / num_docs as f32,
                term_freq as f32,
                1 as usize
            );

            if term_freq > 0 {
                let entry = segment_term_scores.entry(term_text).or_insert((0.0, 0));
                *entry = avg_score;
            }
        }

        segment_term_scores
    }).reduce(HashMap::new, |mut acc, segment_term_scores| {
        for (term, (score, score_count)) in segment_term_scores {
            let entry = acc.entry(term.clone()).or_insert((0.0, 0));
            entry.0 += score;
            if score_count >= entry.1 {
                entry.1 = score_count;
            }
        }
        acc
    }).into_iter().map(|(term, (total_score, count))| (term, total_score)).collect();


    let mut sorted_terms: Vec<(String, Score)> = term_scores.into_iter().collect();
    sorted_terms.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let top_terms: HashMap<String, Score> = sorted_terms.into_iter().take(num_terms).collect();
    Ok(top_terms)
}

fn get_directory_size(path: &Path) -> std::io::Result<u64> {
    let mut size = 0;
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let metadata = entry.metadata()?;
        size += metadata.len();
    }
    Ok(size)
}
