-- Make the two search functions look harder for the closest matches.
--
-- The vector index is approximate. At its default effort (hnsw.ef_search = 40) it found 84% of
-- the true top 8 on 49,000 rows, and for some searches none of them. At 200 it found 96%, for
-- about 1 ms more per search. The setting applies only inside these functions.
--
-- Apply:   supabase db query --remote -f <this file>
-- Undo:    alter function public.match_code_embeddings(extensions.vector, integer, double precision)
--            reset hnsw.ef_search;   (and the same for match_code_embeddings_archive)

begin;

-- Loads the vector extension in this session, so that its setting is known below.
do $$ begin perform '[1]'::extensions.vector; end $$;

alter function public.match_code_embeddings(extensions.vector, integer, double precision)
  set hnsw.ef_search = 200;
alter function public.match_code_embeddings_archive(extensions.vector, integer, double precision)
  set hnsw.ef_search = 200;

commit;
