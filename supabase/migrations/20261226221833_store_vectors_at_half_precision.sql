-- Store search vectors at half precision (halfvec) to roughly halve the space they take.
-- Affects only the context engine's two tables and their two search functions.
--
-- Needs pgvector 0.7 or later. Both tables are locked until it finishes.
-- Everything runs in one transaction: if any step fails, nothing changes.
--
-- Apply:   supabase db query --remote -f <this file>
-- Undo:    the same steps with vector(768) and vector_cosine_ops, then index the projects again.

begin;

set local lock_timeout = '15s';
set local statement_timeout = '15min';

do $$
begin
  if to_regtype('extensions.halfvec') is null then
    raise exception 'halfvec is not available: update the vector extension to 0.7 or later first';
  end if;
end $$;

-- Drop whatever index covers the vectors, under any name.
do $$
declare found record;
begin
  for found in
    select distinct i.indexrelid::regclass as name
    from pg_index i
    join pg_attribute a on a.attrelid = i.indrelid and a.attnum = any (i.indkey)
    where i.indrelid in ('public.code_embeddings'::regclass, 'public.code_embeddings_archive'::regclass)
      and a.attname = 'embedding'
  loop
    execute format('drop index %s', found.name);
  end loop;
end $$;

alter table public.code_embeddings
  alter column embedding type extensions.halfvec(768) using embedding::extensions.halfvec(768);
alter table public.code_embeddings_archive
  alter column embedding type extensions.halfvec(768) using embedding::extensions.halfvec(768);

create index idx_code_embeddings_embedding
  on public.code_embeddings using hnsw (embedding extensions.halfvec_cosine_ops);
create index code_embeddings_archive_embedding_idx
  on public.code_embeddings_archive using hnsw (embedding extensions.halfvec_cosine_ops);

-- Same names, arguments and results, so the engine needs no change.
create or replace function public.match_code_embeddings(
  query_embedding extensions.vector,
  match_count     integer default 8,
  match_threshold double precision default 0.3
)
returns table (id uuid, path text, chunk text, similarity double precision)
language plpgsql
set search_path to 'public', 'extensions'
as $$
declare
  query extensions.halfvec(768) := query_embedding::extensions.halfvec(768);
begin
  return query
  select ce.id, ce.path, ce.chunk, 1 - (ce.embedding <=> query) as similarity
  from public.code_embeddings ce
  where 1 - (ce.embedding <=> query) > match_threshold
  order by ce.embedding <=> query
  limit match_count;
end;
$$;

create or replace function public.match_code_embeddings_archive(
  query_embedding extensions.vector,
  match_count     integer default 8,
  match_threshold double precision default 0.3
)
returns table (id uuid, path text, chunk text, similarity double precision)
language sql stable
set search_path to 'public', 'extensions'
as $$
  select a.id, a.path, a.chunk, 1 - (a.embedding <=> query_embedding::extensions.halfvec(768)) as similarity
  from public.code_embeddings_archive a
  where (a.path like 'agent\_run://%' or a.path like '%context-store/artifacts%')
    and 1 - (a.embedding <=> query_embedding::extensions.halfvec(768)) > match_threshold
  order by a.embedding <=> query_embedding::extensions.halfvec(768)
  limit match_count;
$$;

commit;
