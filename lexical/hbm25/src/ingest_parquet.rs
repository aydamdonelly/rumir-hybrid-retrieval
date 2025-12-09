extern crate tantivy;
extern crate rayon;
extern crate lancedb;
extern crate arrow;

use std::time::Instant;
use tantivy::schema::*;
use tantivy::schema::{Schema};
use tantivy::{Index};
use tantivy::schema::document::TantivyDocument;
use tantivy::indexer::IndexWriter;
use std::sync::{Arc, Mutex};
use std::path::Path;
use std::fs::{create_dir_all};
use std::error::Error;
use polars::prelude::*;
use tantivy::tokenizer::*;
use std::fs;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::thread;
use std::time::Duration;
use linfa_preprocessing::tf_idf_vectorization::TfIdfVectorizer;
use linfa_preprocessing::tf_idf_vectorization::FittedTfIdfVectorizer;
use linfa_clustering::KMeans;
use linfa_nn::distance::L2Dist;
use linfa::traits::{Fit, Predict};
use linfa::dataset::DatasetBase;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::{RowAccessor};
use std::collections::HashSet;
use ndarray::{Array1, Array2};
use sprs::CsMat;

fn create_index_at_directory(index_path: &Path, custom_es: &mut TextAnalyzer) -> tantivy::Result<Index> {
    let mut schema_builder = Schema::builder();
    let text_field_options = TextFieldIndexing::default().set_index_option(IndexRecordOption::WithFreqs);
    let text_options = TextOptions::default().set_indexing_options(text_field_options);

    schema_builder.add_text_field("body", text_options);
    let schema = schema_builder.build();
    let index = Index::create_in_dir(index_path, schema)?;
    index.tokenizers().register("custom_es", custom_es.clone());
    let mut writer: IndexWriter = index.writer(30_000_000)?;
    writer.commit()?;
    Ok(index)
}

fn read_chunks<F>(file_path: &str, mut callback: F)
where
    F: FnMut(String) -> bool,
{
    let file = File::open(file_path).expect("Unable to open file");

    let reader = SerializedFileReader::new(file).expect("Failed to create SerializedFileReader");
    let row_iter = reader.get_row_iter(None).expect("Failed to get row iterator");

    for row_result in row_iter {
        let row = row_result.expect("Error reading row");
        if let Ok(chunk) = row.get_string(3) {
            if !callback(chunk.to_string()) {
                break;
            }
        }
    }

}

fn get_sorted_parquet_files(directory: &str) -> Vec<PathBuf> {
    let mut parquet_files: Vec<_> = fs::read_dir(directory)
        .unwrap()
        .filter_map(|entry| {
            let entry = entry.unwrap();
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("parquet") {
                if let Some(file_stem) = path.file_stem().and_then(|s| s.to_str()) {
                    if let Ok(id) = file_stem.parse::<i32>() {
                        return Some((id, path));
                    }
                }
            }
            None
        })
        .collect();

    parquet_files.sort_by_key(|&(id, _)| id);

    parquet_files.into_iter().map(|(_, path)| path).collect()
}

fn create_index_writer(index: &Index, retries: usize) -> Arc<Mutex<IndexWriter>> {
    for attempt in 0..=retries {
        match index.writer(30_000_000) {
            Ok(writer) => return Arc::new(Mutex::new(writer)),
            Err(e) if attempt < retries => {
                eprintln!("Retry {}/{}: Failed to create IndexWriter: {:?}", attempt + 1, retries, e);
                thread::sleep(Duration::from_secs(1)); // Wait before retrying
            }
            Err(e) => {
                eprintln!("Failed after {} retries: {:?}", retries, e);
                std::process::exit(1); // Exit gracefully after exhausting retries
            }
        }
    }
    unreachable!()
}

fn create_clusters(
    chunks: Vec<String>,
    n_clusters: usize,
    custom_es: &mut TextAnalyzer
) -> (KMeans<f64, L2Dist>, FittedTfIdfVectorizer) {
    let file = File::open("./vocab.txt").expect("Unable to open vocab.txt");
    let reader = BufReader::new(file);

    let words_string: String = reader
        .lines()
        .map(|line| line.expect("Unable to read line").trim().to_string())
        .collect::<Vec<String>>()
        .join(" ");

    let words :&str = &words_string;

    let vocab: HashSet<String> = tokenize_chunk(custom_es, &words)
        .split_whitespace()
        .map(String::from)
        .collect();

    let vocab_vec: Vec<String> = vocab.into_iter().collect();

    let vectorizer = TfIdfVectorizer::default()
        .fit_vocabulary(&vocab_vec).unwrap();

    let ndarray_chunks = Array1::from(chunks.clone());
    let transformed_data: CsMat<f64> = vectorizer.transform(&ndarray_chunks);
    let dense_data: Array2<f64> = transformed_data.to_dense();
    let dataset = DatasetBase::from(dense_data);

    let kmeans = KMeans::params(n_clusters)
        .fit(&dataset)
        .expect("KMeans fitting failed");

    (kmeans, vectorizer)
}

fn process_chunk(
    chunk: &str,
    vectorizer: &FittedTfIdfVectorizer,
    kmeans: &KMeans<f64, L2Dist>,
    custom_es: &mut TextAnalyzer,
) -> usize {
    let filtered_chunk = tokenize_chunk(custom_es, chunk);
    let one_chunk = vec![filtered_chunk.to_string()];
    let ndarray_chunk = Array1::from(one_chunk);
    let transformed_data: CsMat<f64> = vectorizer.transform(&ndarray_chunk);
    let dense_data: Array2<f64> = transformed_data.to_dense();
    let dataset = DatasetBase::from(dense_data);

    let dataset = kmeans.predict(dataset);
    let target_index: usize = dataset.targets()[0];
    //println!("Target index {}", target_index);
    target_index
}

fn select_chunks(parquet_directory: &str, limit: usize) -> Result<Vec<String>, PolarsError> {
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
    Ok(chunks)
}

fn tokenize_chunk(custom_es: &mut TextAnalyzer, chunk: &str) -> String {
    let mut token_texts = Vec::new();
    let mut token_stream = custom_es.token_stream(chunk);
    while token_stream.advance() {
        let token = token_stream.token();
        token_texts.push(token.text.clone());
    }
    token_texts.join(" ")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let num_clusters = 100;
    let chunk_count = 100000;
    let leaf_index_path = "indexes/rtantivy_index_";
    let parquet_directory = "/ssd/umesh/arxiv/";

    let mut custom_es = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(RemoveLongFilter::limit(40))
        .filter(LowerCaser)
        .filter(AlphaNumOnlyFilter)
        .filter(StopWordFilter::new(Language::English).unwrap())
        .filter(Stemmer::new(Language::English))
        .build();

    let chunks = select_chunks(parquet_directory, num_clusters * 10)?;

    let filtered_chunks: Vec<String> = chunks
        .iter()
        .map(|s| tokenize_chunk(&mut custom_es, s.as_str()))
        .collect();

    let (kmeans, vectorizer) = create_clusters(filtered_chunks, num_clusters, &mut custom_es);

    let indexes: Vec<_> = (0..num_clusters)
        .map(|i| {
            let directory_path = format!("{}{}", leaf_index_path, i);
            create_dir_all(&directory_path)?;
            create_index_at_directory(Path::new(&directory_path), &mut custom_es)
        })
        .collect::<Result<Vec<_>, _>>()?;

    let writers: Vec<Arc<Mutex<IndexWriter>>> = indexes
        .iter().map(|index| create_index_writer(index, 3)).collect();

    let writers = Arc::new(writers);

    let parquet_files = get_sorted_parquet_files("/ssd/umesh/arxiv/");
    let mut chunk_ix = 0;
    let mut start_time = Instant::now();

    for path in parquet_files {
        let file_path = path.to_str().unwrap();
        read_chunks(file_path, |chunk_value| {
            let cluster_index = process_chunk(&chunk_value, &vectorizer, &kmeans, &mut custom_es);
            let mut doc = TantivyDocument::default();
            let index: &Index = &indexes[cluster_index];
            let field_body = index.schema().get_field("body").unwrap();
            //let field_id = index.schema().get_field("doc_id").unwrap();
            doc.add_text(field_body, chunk_value.clone());
            writers[cluster_index].lock().unwrap().add_document(doc).unwrap();
            chunk_ix += 1;
            chunk_ix < chunk_count
        });

        writers.iter().for_each(|writer| {
            writer.lock().unwrap().commit().unwrap();
        });

        if chunk_ix > chunk_count {
            break;
        }

        if chunk_ix % 1000 == 0 {
            println!("Ingested {} chunks in {:?}", chunk_ix, start_time.elapsed());
            start_time = Instant::now();
        }

        println!("Committed documents for file: {}", file_path);
    }

    Ok(())
}
