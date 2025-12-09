extern crate tantivy;
extern crate rayon;
extern crate lancedb;
extern crate arrow;

use tantivy::schema::*;
use tantivy::{Index};
use tantivy::schema::document::TantivyDocument;
use tantivy::indexer::IndexWriter;
use rayon::prelude::*;
use std::sync::{Arc, Mutex};
use std::path::Path;
use std::fs::{create_dir_all, File};
use std::io::{BufRead, BufReader};
use std::error::Error;
use lancedb::connect;
use arrow_schema::{Schema as ArrowSchema, Field, DataType};
use rand::seq::SliceRandom;
use rand::thread_rng;

fn read_vocabulary(file_path: &str) -> Result<Vec<String>, Box<dyn Error>> {
    let file = File::open(file_path)?;
    let reader = BufReader::new(file);
    let vocabulary = reader.lines().collect::<Result<Vec<_>, _>>()?;
    Ok(vocabulary)
}

fn create_index_at_directory(index_path: &Path) -> tantivy::Result<Index> {
    let mut schema_builder = Schema::builder();
    let text_field_options = TextFieldIndexing::default().set_index_option(IndexRecordOption::WithFreqs);
    let text_options = TextOptions::default().set_indexing_options(text_field_options);

    schema_builder.add_text_field("body", text_options);
    let schema = schema_builder.build();
    let index = Index::create_in_dir(index_path, schema)?;
    let mut writer: IndexWriter = index.writer(30_000_000)?;
    writer.commit()?;
    Ok(index)
}

fn generate_document(vocabulary: &[String], num_words: usize) -> String {
    let mut rng = thread_rng();
    (0..num_words)
        .map(|_| vocabulary.choose(&mut rng).unwrap().clone())
        .collect::<Vec<_>>()
        .join(" ")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let table_name = "indexed_documents".to_string();
    let num_clusters = 1;
    let num_docs = 100000000;
    let leaf_index_path = "indexes/ztantivy_index_";
    let terms_per_doc = 100;

    let vocabulary = read_vocabulary("vocab.txt")?;

    let db = connect("data/sample-lancedb").execute().await?;

    db.drop_table(&table_name).await?;

    let arrow_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("text", DataType::Utf8, false),
    ]));

    db.create_empty_table(&table_name, arrow_schema).execute().await?;

    let indexes: Vec<_> = (0..num_clusters)
        .map(|i| {
            let directory_path = format!("{}{}", leaf_index_path, i);
            create_dir_all(&directory_path)?;
            create_index_at_directory(Path::new(&directory_path))
        })
    .collect::<Result<Vec<_>, _>>()?;

    let writers: Vec<Arc<Mutex<IndexWriter>>> = indexes
        .iter()
        .map(|index| Arc::new(Mutex::new(index.writer(30_000_000).unwrap())))
        .collect();
    let writers = Arc::new(writers);

    let step_size = 5000;
    for batch_start in (0..num_docs).step_by(step_size) {
        let batch_end = (batch_start + step_size).min(num_docs);
        let num_docs_in_batch = batch_end - batch_start;

        (0..num_docs_in_batch).into_par_iter().for_each(|i| {
            let writers = Arc::clone(&writers);
            let cluster_index = (batch_start + i) % num_clusters;

            let mut doc = TantivyDocument::default();
            let index = &indexes[cluster_index];
            let field_body = index.schema().get_field("body").unwrap();
            doc.add_text(field_body, generate_document(&vocabulary, terms_per_doc));

            writers[cluster_index].lock().unwrap().add_document(doc).unwrap();
        });

        writers.iter().for_each(|writer| {
            writer.lock().unwrap().commit().unwrap();
        });

        println!("Committed documents for batch: {} to {}", batch_start, batch_end - 1);
    }
    

    println!("Indexing complete! Indexed {} documents into {} clusters.", num_docs, num_clusters);
    Ok(())
}
