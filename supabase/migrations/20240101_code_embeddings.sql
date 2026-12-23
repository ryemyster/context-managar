-- Code embeddings table for context-engine vector search: repo code + curated notes.
-- Engine output goes to code_embeddings_archive (see the later migrations).
--
-- Matches the live table as of 2026-12-22. Earlier revisions of this file used a
-- bigint id, indexed_at, and an ivfflat index, which the project never had.
-- Embedding model: nomic-embed-text (768 dimensions)

create extension if not exists vector with schema extensions;

create table if not exists public.code_embeddings (
  id          uuid primary key default gen_random_uuid(),
  path        text not null,
  chunk       text not null,
  chunk_hash  text,
  embedding   extensions.vector(768),
  metadata    jsonb default '{}'::jsonb,
  created_at  timestamp default now()
);

create unique index if not exists idx_code_embeddings_chunk_hash
  on public.code_embeddings (chunk_hash);
create index if not exists idx_code_embeddings_path
  on public.code_embeddings (path);
create index if not exists idx_code_embeddings_embedding
  on public.code_embeddings using hnsw (embedding extensions.vector_cosine_ops);

-- No policies: only the service role can read or write.
alter table public.code_embeddings enable row level security;

create or replace function public.match_code_embeddings(
  query_embedding extensions.vector,
  match_count     integer default 8,
  match_threshold double precision default 0.3
)
returns table (id uuid, path text, chunk text, similarity double precision)
language plpgsql
set search_path to 'public', 'extensions'
as $$
begin
  return query
  select ce.id, ce.path, ce.chunk, 1 - (ce.embedding <=> query_embedding) as similarity
  from public.code_embeddings ce
  where 1 - (ce.embedding <=> query_embedding) > match_threshold
  order by ce.embedding <=> query_embedding
  limit match_count;
end;
$$;
