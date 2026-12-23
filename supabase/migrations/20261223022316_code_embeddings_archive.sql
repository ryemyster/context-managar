-- Archive for the engine's own output (agent runs, endpoint artifacts) and for
-- code chunks retired from code_embeddings. Keeps code and note search clean
-- without losing history; the agent's memory search reads both tables.
--
-- The vector index is a separate migration so a bulk copy can run first.

create table if not exists public.code_embeddings_archive (
  id          uuid primary key default gen_random_uuid(),
  path        text not null,
  chunk       text not null,
  chunk_hash  text unique,
  embedding   extensions.vector(768),
  metadata    jsonb default '{}'::jsonb,
  created_at  timestamp default now(),
  archived_at timestamptz not null default now()
);

create index if not exists code_embeddings_archive_path_idx
  on public.code_embeddings_archive (path);

-- Same protection as code_embeddings: RLS on with no policies, so only the
-- service role can read or write it.
alter table public.code_embeddings_archive enable row level security;
revoke all on public.code_embeddings_archive from anon, authenticated;

-- Generated output only: the archive also holds copies of code and notes that
-- are still searchable in code_embeddings.
create or replace function public.match_code_embeddings_archive(
  query_embedding extensions.vector,
  match_count     integer default 8,
  match_threshold double precision default 0.3
)
returns table (id uuid, path text, chunk text, similarity double precision)
language sql stable
set search_path to 'public', 'extensions'
as $$
  select a.id, a.path, a.chunk, 1 - (a.embedding <=> query_embedding) as similarity
  from public.code_embeddings_archive a
  where (a.path like 'agent\_run://%' or a.path like '%context-store/artifacts%')
    and 1 - (a.embedding <=> query_embedding) > match_threshold
  order by a.embedding <=> query_embedding
  limit match_count;
$$;
revoke all on function public.match_code_embeddings_archive(extensions.vector, integer, double precision)
  from public, anon, authenticated;
grant execute on function public.match_code_embeddings_archive(extensions.vector, integer, double precision)
  to service_role;
