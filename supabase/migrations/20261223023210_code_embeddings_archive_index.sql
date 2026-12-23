create index if not exists code_embeddings_archive_embedding_idx
  on public.code_embeddings_archive
  using hnsw (embedding extensions.vector_cosine_ops);
