# サービスの役割と起動方法

| プロセス | 起動スクリプト | 役割 |
| --- | --- | --- |
| Webサーバー | `scripts/serve.py` | ログイン，プロジェクト管理，アノテーションの表示・保存を担当します． |
| AIワーカー | `scripts/ai_worker.py` | 推論や追跡の依頼を順番に処理します．初期設定では動作確認用の模擬モデルを使用します． |
| SAMサービス | `scripts/serve_sam.py` | AIワーカーから依頼を受け，SAMで推論します．同じPCからの接続を受け付けます． |
| メンテナンスワーカー | `scripts/maintenance_worker.py` | データの書き出し，文字起こしの準備，定期バックアップを担当します．バックアップを利用するには，専用の保存先を設定してください． |

各スクリプトには `--config config/development.toml` を指定します．SAMを使う場合は，モデルと専用のPython環境を用意し，`config/ai.toml` にGPUの使用条件を設定してください．AIワーカーの起動オプションは次のコマンドで確認できます．

```bash
.venv/bin/python scripts/ai_worker.py --help
```

SAMサービスで使用するライブラリのバージョンは `services/sam-runtime.lock` に記載しています．
