### Hierarchical BM25 Index
<img src="https://github.ibm.com/StorageResearch/lexical/assets/50999/da89b229-f487-4772-97ba-8d7892c960bb" width="500">

### Library
**./lib/src/lib.rs contains support for..**
- Creating root index from already constructed leaf indexes (`create_root_index`) 
- Searching the hierarchical index (`search_index`). The function first searches the root index and then searches the top most leaf index.
- Verifying index (`verify_index`). The function prints the details of the provided index.
- Merging segments (`merge_segments`)

### Hierarchical Index
**./hbm/src/tantivy_ops.rs uses the lib for..**
- Generating queries from vocabulary
- Searching the hierarchical index using the generated queries (`search_generated_terms`)

**./hbm/src/create_indexes.py uses lib for..**
- Generating documents from vocabulary
- Creating leaf indexes at the defined path using the standard tantivy library.

The user need to modify the following in create_indexes.py

```
table_name = "indexed_documents"
num_clusters = 100_000
num_docs = 100_000_000
leaf_index_path = "indexes3/tantivy_index_"
terms_per_doc = 100
```
