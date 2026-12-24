CREATE UNIQUE INDEX revision_actor_pair ON revision_actors(revision_id,user_id);
CREATE TABLE revision_requirements(
 revision_id TEXT PRIMARY KEY REFERENCES revisions(id), user_id TEXT NOT NULL REFERENCES users(id),
 FOREIGN KEY(revision_id,user_id) REFERENCES revision_actors(revision_id,user_id) DEFERRABLE INITIALLY DEFERRED
) STRICT;
CREATE TRIGGER require_new_actor AFTER INSERT ON revisions BEGIN
 INSERT INTO revision_requirements VALUES(NEW.id,NEW.actor);
END;
CREATE TRIGGER reject_duplicate_media_versions BEFORE INSERT ON media_versions WHEN EXISTS(SELECT 1 FROM media_versions WHERE (project_id=NEW.project_id AND id=NEW.id)) BEGIN SELECT RAISE(ABORT,'immutable identity duplicate'); END;
CREATE TRIGGER reject_duplicate_frames BEFORE INSERT ON frames WHEN EXISTS(SELECT 1 FROM frames WHERE (project_id=NEW.project_id AND media_id=NEW.media_id AND source_frame=NEW.source_frame) OR (project_id=NEW.project_id AND id=NEW.id)) BEGIN SELECT RAISE(ABORT,'immutable identity duplicate'); END;
CREATE TRIGGER reject_duplicate_class_registry BEFORE INSERT ON class_registry WHEN EXISTS(SELECT 1 FROM class_registry WHERE (project_id=NEW.project_id AND id=NEW.id) OR (project_id=NEW.project_id AND value=NEW.value)) BEGIN SELECT RAISE(ABORT,'immutable identity duplicate'); END;
CREATE TRIGGER reject_duplicate_objects BEFORE INSERT ON objects WHEN EXISTS(SELECT 1 FROM objects WHERE (project_id=NEW.project_id AND media_id=NEW.media_id AND id=NEW.id)) BEGIN SELECT RAISE(ABORT,'immutable identity duplicate'); END;
CREATE TRIGGER reject_duplicate_classes BEFORE INSERT ON classes WHEN EXISTS(SELECT 1 FROM classes WHERE (project_id=NEW.project_id AND set_id=NEW.set_id AND name=NEW.name) OR (project_id=NEW.project_id AND set_id=NEW.set_id AND value=NEW.value)) BEGIN SELECT RAISE(ABORT,'immutable identity duplicate'); END;
CREATE TRIGGER reject_duplicate_revisions BEFORE INSERT ON revisions WHEN EXISTS(SELECT 1 FROM revisions WHERE (id=NEW.id) OR (project_id=NEW.project_id AND frame_id=NEW.frame_id AND id=NEW.id)) BEGIN SELECT RAISE(ABORT,'immutable identity duplicate'); END;
CREATE TRIGGER reject_duplicate_class_sets BEFORE INSERT ON class_sets WHEN EXISTS(SELECT 1 FROM class_sets WHERE (project_id=NEW.project_id AND id=NEW.id)) BEGIN SELECT RAISE(ABORT,'immutable identity duplicate'); END;
CREATE TRIGGER reject_duplicate_users BEFORE INSERT ON users WHEN EXISTS(SELECT 1 FROM users WHERE (id=NEW.id)) BEGIN SELECT RAISE(ABORT,'immutable identity duplicate'); END;
CREATE TRIGGER reject_duplicate_revision_actors BEFORE INSERT ON revision_actors WHEN EXISTS(SELECT 1 FROM revision_actors WHERE (revision_id=NEW.revision_id)) BEGIN SELECT RAISE(ABORT,'immutable identity duplicate'); END;
CREATE TRIGGER reject_duplicate_revision_requirements BEFORE INSERT ON revision_requirements WHEN EXISTS(SELECT 1 FROM revision_requirements WHERE revision_id=NEW.revision_id) BEGIN SELECT RAISE(ABORT,'immutable identity duplicate'); END;
CREATE TRIGGER immutable_requirements_update BEFORE UPDATE ON revision_requirements BEGIN SELECT RAISE(ABORT,'immutable requirement'); END;
CREATE TRIGGER immutable_requirements_delete BEFORE DELETE ON revision_requirements BEGIN SELECT RAISE(ABORT,'immutable requirement'); END;
