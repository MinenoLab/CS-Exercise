CREATE TABLE projects(id TEXT PRIMARY KEY, name TEXT NOT NULL CHECK(length(name)>0)) STRICT;
CREATE TABLE media_versions(
 project_id TEXT NOT NULL REFERENCES projects(id), id TEXT NOT NULL,
 kind TEXT NOT NULL CHECK(kind IN ('image','video')), source_key TEXT NOT NULL,
 PRIMARY KEY(project_id,id)
) STRICT;
CREATE TABLE frames(
 project_id TEXT NOT NULL, id TEXT NOT NULL, media_id TEXT NOT NULL,
 source_frame INTEGER NOT NULL CHECK(source_frame>=0), width INTEGER NOT NULL CHECK(width>0), height INTEGER NOT NULL CHECK(height>0),
 PRIMARY KEY(project_id,id), UNIQUE(project_id,media_id,source_frame),
 FOREIGN KEY(project_id,media_id) REFERENCES media_versions(project_id,id), CHECK(width*height<=32000000)
) STRICT;
CREATE TABLE class_sets(project_id TEXT NOT NULL REFERENCES projects(id), id TEXT NOT NULL, sealed INTEGER NOT NULL DEFAULT 0 CHECK(sealed IN(0,1)), PRIMARY KEY(project_id,id)) STRICT;
CREATE TABLE class_registry(
 project_id TEXT NOT NULL REFERENCES projects(id), value INTEGER NOT NULL CHECK(value BETWEEN 1 AND 65533),
 id TEXT NOT NULL, PRIMARY KEY(project_id,value), UNIQUE(project_id,id)
) STRICT;
CREATE TABLE objects(
 project_id TEXT NOT NULL, media_id TEXT NOT NULL, id INTEGER NOT NULL CHECK(id BETWEEN 1 AND 4294967295),
 class_value INTEGER NOT NULL, PRIMARY KEY(project_id,media_id,id),
 FOREIGN KEY(project_id,media_id) REFERENCES media_versions(project_id,id),
 FOREIGN KEY(project_id,class_value) REFERENCES class_registry(project_id,value)
) STRICT;
CREATE TABLE classes(
 project_id TEXT NOT NULL, set_id TEXT NOT NULL, value INTEGER NOT NULL CHECK(value BETWEEN 1 AND 65533),
 name TEXT NOT NULL CHECK(length(name)>0), color TEXT NOT NULL CHECK(length(color)=7 AND substr(color,1,1)='#' AND substr(color,2) NOT GLOB '*[^0-9A-Fa-f]*'),
 PRIMARY KEY(project_id,set_id,value), UNIQUE(project_id,set_id,name),
 FOREIGN KEY(project_id,set_id) REFERENCES class_sets(project_id,id),
 FOREIGN KEY(project_id,value) REFERENCES class_registry(project_id,value)
) STRICT;
CREATE TRIGGER classes_sealed BEFORE INSERT ON classes WHEN (SELECT sealed FROM class_sets WHERE project_id=NEW.project_id AND id=NEW.set_id)=1 BEGIN SELECT RAISE(ABORT,'sealed class set'); END;
CREATE TRIGGER sets_sealed BEFORE UPDATE ON class_sets WHEN OLD.sealed=1 OR NEW.project_id<>OLD.project_id OR NEW.id<>OLD.id BEGIN SELECT RAISE(ABORT,'immutable class set'); END;
CREATE TABLE revisions(
 project_id TEXT NOT NULL, frame_id TEXT NOT NULL, id TEXT NOT NULL,
 parent_id TEXT, class_set TEXT NOT NULL, mask_hash TEXT NOT NULL CHECK(length(mask_hash)=64),
 objects_json TEXT NOT NULL CHECK(json_valid(objects_json) AND json_type(objects_json)='object'), actor TEXT NOT NULL CHECK(length(actor)>0),
 provenance_json TEXT NOT NULL CHECK(json_valid(provenance_json) AND json_type(provenance_json)='object'), created_at TEXT NOT NULL,
 PRIMARY KEY(project_id,frame_id,id), UNIQUE(id),
 FOREIGN KEY(project_id,frame_id) REFERENCES frames(project_id,id),
 FOREIGN KEY(project_id,frame_id,parent_id) REFERENCES revisions(project_id,frame_id,id),
 FOREIGN KEY(project_id,class_set) REFERENCES class_sets(project_id,id)
) STRICT;
CREATE TRIGGER revisions_sealed BEFORE INSERT ON revisions WHEN NOT EXISTS(SELECT 1 FROM class_sets WHERE project_id=NEW.project_id AND id=NEW.class_set AND sealed=1) BEGIN SELECT RAISE(ABORT,'class set not sealed'); END;
CREATE TABLE heads(
 project_id TEXT NOT NULL, frame_id TEXT NOT NULL, revision_id TEXT NOT NULL,
 PRIMARY KEY(project_id,frame_id),
 FOREIGN KEY(project_id,frame_id,revision_id) REFERENCES revisions(project_id,frame_id,id)
) STRICT;

CREATE TRIGGER no_delete_class_sets BEFORE DELETE ON class_sets BEGIN SELECT RAISE(ABORT,'immutable class set'); END;
