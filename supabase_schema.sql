-- Run once in Supabase Dashboard > SQL Editor.
-- Auth accounts live in Supabase Auth; this table records sign-in activity.

create table if not exists public.activity_events (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references auth.users (id) on delete cascade,
    email text not null,
    event text not null check (event in ('signup', 'login', 'logout')),
    created_at timestamptz not null default now()
);

alter table public.activity_events enable row level security;
revoke all on table public.activity_events from anon, authenticated;
grant insert on table public.activity_events to authenticated;

drop policy if exists "users record their own activity" on public.activity_events;
create policy "users record their own activity"
    on public.activity_events
    for insert
    to authenticated
    with check (
        auth.uid() = user_id
        and email = (select auth.jwt() ->> 'email')
        and event in ('login', 'logout')
    );

create or replace function public.log_auth_signup()
returns trigger
language plpgsql
security definer
set search_path = ''
set row_security = off
as $$
begin
    insert into public.activity_events (user_id, email, event)
    values (new.id, new.email, 'signup');
    return new;
end;
$$;

drop trigger if exists on_auth_user_created_log_signup on auth.users;
create trigger on_auth_user_created_log_signup
    after insert on auth.users
    for each row execute function public.log_auth_signup();
