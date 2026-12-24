-- Storage used by the context engine's two tables, for the stats dashboard.
-- Read-only: it reports sizes and touches no rows. Only the service role may call it.
--
-- Apply:   supabase db query --remote -f <this file>
-- Undo:    drop function public.context_engine_storage();

create or replace function public.context_engine_storage()
returns jsonb
language sql
stable
security invoker
set search_path to ''
as $$
  select jsonb_build_object(
    -- The whole database, which other projects share.
    'database_bytes', pg_catalog.pg_database_size(pg_catalog.current_database()),
    'tables', coalesce(
      jsonb_object_agg(
        c.relname,
        jsonb_build_object(
          'data_bytes',  pg_catalog.pg_table_size(c.oid),
          'index_bytes', pg_catalog.pg_indexes_size(c.oid)
        )
      ),
      '{}'::jsonb
    )
  )
  from pg_catalog.pg_class c
  join pg_catalog.pg_namespace n on n.oid = c.relnamespace
  where n.nspname = 'public'
    and c.relkind = 'r'
    and c.relname in ('code_embeddings', 'code_embeddings_archive');
$$;

revoke all on function public.context_engine_storage() from public, anon, authenticated;
grant execute on function public.context_engine_storage() to service_role;

-- Lets the REST API find the function at once instead of after its next reload.
notify pgrst, 'reload schema';
