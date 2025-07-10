use tantivy::schema::*;
use tantivy::{doc, Index, TantivyDocument};

fn main() -> tantivy::Result<()> {
    // Step 1: Define the schema
    let mut schema_builder = Schema::builder();
    let title = schema_builder.add_text_field("title", TEXT | STORED);
    let body = schema_builder.add_text_field("body", TEXT | STORED);
    let schema = schema_builder.build();

    // Step 2: Create the index
    let index = Index::create_in_ram(schema.clone());

    // Step 3: Create an index writer
    let mut index_writer = index.writer(50_000_000)?;

    // Step 4: Add documents to the index
    index_writer.add_document(doc!(
        title => "Document 1",
        body => "This is the body of document 1"
    ));
    index_writer.add_document(doc!(
        title => "Document 2",
        body => "This is the body of document 2"
    ));
    index_writer.add_document(doc!(
        title => "Document 3",
        body => "This is the body of document 3"
    ));

    // Step 5: Commit the changes
    index_writer.commit()?;

    // Step 6: Create a reader and searcher
    let reader = index.reader()?;
    let searcher = reader.searcher();

    // Step 7: Use BM25 for scoring (default)
    let query_parser = tantivy::query::QueryParser::for_index(&index, vec![title, body]);
    let query = query_parser.parse_query("body")?;
    let top_docs = searcher.search(&query, &tantivy::collector::TopDocs::with_limit(10))?;

    // Step 8: Print the search results
    for (score, doc_address) in top_docs {
        let retrieved_doc: TantivyDocument = searcher.doc(doc_address)?;
        println!("Document score {}: {:?}", score, retrieved_doc);
    }

    Ok(())
}