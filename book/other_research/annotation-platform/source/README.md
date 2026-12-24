# Annotation Platform

画像や動画に写っている対象を塗り分け，学習用のアノテーションを作成するWebアプリです．ブラシで領域を描くほか，SAMで対象を指定し，後続のフレームまで追跡できます．編集結果はフレームごとに自動保存されます．確認を終えたデータには編集ロックをかけて書き出せます．

試用する方は，担当者から案内されたURLをブラウザで開き，発行されたアカウントでログインしてください．操作に迷った箇所や改善のご希望は，担当者に口頭でお知らせください．

## 開発環境の準備

Linux，Python 3.12以上，uv，FFmpegを使用します．次のコマンドはリポジトリのルートで実行してください．

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock
cp -n config/development.example.toml config/development.toml
cp -n config/local.example.toml config/local.toml
cp -n config/web.example.toml config/web.toml
cp -n config/ai.example.toml config/ai.toml
```

データの保存先は，リポジトリの外に作成してください．コードとデータのディレクトリは，一方が他方の中に入らないように配置します．次の4項目には，お使いの環境に合わせた絶対パスを指定します．

| `config/development.toml` の項目 | 指定する場所 |
| --- | --- |
| `code_dir` | リポジトリのルート．`pwd -P` で確認できます． |
| `data_dir` | 作成したデータ保存用ディレクトリ |
| `database_path` | データ保存先に置くSQLiteファイル |
| `log_path` | データ保存先に置くログファイル |

このアプリからアクセスさせたくないディレクトリがある場合は，その絶対パスを `config/local.toml` の `protected_dirs` に記入します．保護する場所がなければ，空の配列のままで使用できます．Gitで共有するのは設定例です．実際の保存先や接続先は各環境で設定します．

## 初期管理者の登録と起動

初めて利用するときは，データベースを初期化し，最初の管理者を登録します．画面に表示された利用者IDを入力し，続いてパスワードを設定してください．

```bash
.venv/bin/python scripts/init_db.py --config config/development.toml
.venv/bin/python scripts/bootstrap_admin.py --config config/development.toml --display-name 管理者 --confirm-local-bootstrap
read -r -p "表示された利用者ID: " admin_id
.venv/bin/python scripts/set_credentials.py --config config/development.toml --user-id "$admin_id" --username admin
```

次のコマンドでサーバーを起動します．初期設定では，起動したPCのブラウザで `http://127.0.0.1:8082/` を開くとログインできます．

```bash
.venv/bin/python scripts/serve.py --config config/development.toml
```

## HTTPS経由で利用する場合

Cloudflare Tunnelなどのリバースプロキシを使う場合は，`config/web.https.example.toml` を `config/web.https.toml` にコピーします．`allowed_hosts` に公開用のホスト名を設定し，`secure_cookie` は `true` にします．運用中の環境に適用する場合は，セッションの有効期限やアップロード上限などの設定も引き継いでください．

以下は，プロキシとアプリを同じPCで動かす場合の起動例です．プロキシからアプリに公開用のホスト名を `Host` ヘッダーで渡し，`X-Forwarded-Proto` に `https` を指定します．`--trusted-proxy` にはアプリに直接接続するプロキシのIPアドレスを指定してください．

```bash
.venv/bin/python scripts/serve.py --config config/development.toml \
  --web-config config/web.https.toml --trusted-proxy 127.0.0.1
```

管理者は試用者のアカウントを発行し，担当するプロジェクトに追加します．試用を始める前に，一般利用者のアカウントで画像を編集し，画面を開き直して保存した領域が表示されることを確認してください．

## AI・文字起こし・データ出力

SAMによる推論，動画の文字起こし，確認済みデータの出力は，それぞれの処理を担当するプロセスで実行します．SAMと文字起こしには，対応するモデルと実行環境が必要です．[サービスの役割と起動方法](services/README.md)

## テスト

```bash
.venv/bin/python -m unittest discover -s tests
npm --prefix frontend ci
npm --prefix frontend run typecheck
```

ブラウザの操作を確認するときは，Playwright用のChromiumを準備し，試験用に空いているポートを指定します．一時データを使って，ログインから画像登録，描画，自動保存，再読み込みまでを検証します．

```bash
.venv/bin/playwright install chromium
UI_TEST_PORT=18082 .venv/bin/python scripts/browser_smoke.py
```
