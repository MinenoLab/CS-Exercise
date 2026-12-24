ALTER TABLE projects ADD COLUMN description TEXT NOT NULL DEFAULT '';
CREATE TABLE users(
 id TEXT PRIMARY KEY, display_name TEXT NOT NULL CHECK(length(trim(display_name))>0),
 active INTEGER NOT NULL DEFAULT 1 CHECK(active IN(0,1)),
 system_admin INTEGER NOT NULL DEFAULT 0 CHECK(system_admin IN(0,1)),
 can_create_projects INTEGER NOT NULL DEFAULT 0 CHECK(can_create_projects IN(0,1))
) STRICT;
CREATE TABLE project_memberships(
 project_id TEXT NOT NULL REFERENCES projects(id), user_id TEXT NOT NULL REFERENCES users(id),
 role TEXT NOT NULL CHECK(role IN('manager','editor','viewer')),
 PRIMARY KEY(project_id,user_id)
) STRICT;
CREATE TABLE project_permissions(
 project_id TEXT NOT NULL, user_id TEXT NOT NULL, permission TEXT NOT NULL CHECK(permission='export'),
 PRIMARY KEY(project_id,user_id,permission),
 FOREIGN KEY(project_id,user_id) REFERENCES project_memberships(project_id,user_id) ON DELETE CASCADE
) STRICT;
CREATE TABLE frame_edit_guards(
 project_id TEXT NOT NULL, frame_id TEXT NOT NULL, protected INTEGER NOT NULL CHECK(protected IN(0,1)),
 PRIMARY KEY(project_id,frame_id), FOREIGN KEY(project_id,frame_id) REFERENCES frames(project_id,id)
) STRICT;
CREATE TABLE revision_actors(
 revision_id TEXT PRIMARY KEY REFERENCES revisions(id), user_id TEXT NOT NULL REFERENCES users(id)
) STRICT;
CREATE TRIGGER immutable_user_id BEFORE UPDATE OF id ON users BEGIN SELECT RAISE(ABORT,'immutable user id'); END;
CREATE TRIGGER no_delete_user BEFORE DELETE ON users BEGIN SELECT RAISE(ABORT,'disable user instead'); END;
CREATE TRIGGER immutable_revision_actor_update BEFORE UPDATE ON revision_actors BEGIN SELECT RAISE(ABORT,'immutable attribution'); END;
CREATE TRIGGER immutable_revision_actor_delete BEFORE DELETE ON revision_actors BEGIN SELECT RAISE(ABORT,'immutable attribution'); END;
CREATE TRIGGER revision_actor_match BEFORE INSERT ON revision_actors
WHEN NOT EXISTS(SELECT 1 FROM revisions WHERE id=NEW.revision_id AND actor=NEW.user_id)
BEGIN SELECT RAISE(ABORT,'actor mismatch'); END;
