CREATE TABLE credentials(user_id TEXT PRIMARY KEY REFERENCES users(id), username TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL) STRICT;
CREATE TABLE sessions(token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id), csrf TEXT NOT NULL, expires INTEGER NOT NULL) STRICT;
CREATE TABLE login_attempts(key TEXT PRIMARY KEY, count INTEGER NOT NULL, until_time INTEGER NOT NULL) STRICT;
CREATE TABLE media_catalog(project_id TEXT NOT NULL, media_id TEXT NOT NULL, name TEXT NOT NULL, sha256 TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL, frame_count INTEGER NOT NULL, fps REAL NOT NULL, PRIMARY KEY(project_id,media_id), FOREIGN KEY(project_id,media_id) REFERENCES media_versions(project_id,id)) STRICT;
CREATE TABLE audit_log(id INTEGER PRIMARY KEY, user_id TEXT, action TEXT NOT NULL, target TEXT NOT NULL, created INTEGER NOT NULL) STRICT;
CREATE TRIGGER expire_disabled_sessions AFTER UPDATE OF active ON users WHEN NEW.active=0 BEGIN DELETE FROM sessions WHERE user_id=NEW.id; END;
CREATE TRIGGER expire_password_sessions AFTER UPDATE OF password_hash ON credentials BEGIN DELETE FROM sessions WHERE user_id=NEW.user_id; END;
