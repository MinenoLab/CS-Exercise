# SAM3の導入と動作確認

以下はLinux上でAnnotation Platformを起動できるように準備した後の手順です．コマンドは `source/` の直下で実行します．

## 実SAM3を接続する

1. 動作が確認されているSAM3のソースを `services/vendor/sam3/` に配置します．上流のソースと導入情報は [Meta SAM 3](https://github.com/facebookresearch/sam3) を参照してください．
2. SAM3のPython環境を `.venv-sam/` に用意します．`services/sam-runtime.lock` には動作環境で使われたライブラリの版を記載しています．CUDA・PyTorchは導入先のGPUとドライバーに合わせて用意してください．
3. ライセンスに従って入手した `sam3.pt` と `bpe_simple_vocab_16e6.txt.gz` を，`config/development.toml` の `data_dir` 配下の `models/sam3/` に配置します．
4. `config/ai.example.toml` を `config/ai.toml` にコピーします．GPU 0の利用を管理者が許可した環境で `gpu_enabled = true` とし，`allocation` に割当て内容を記入します．`sam_url` は既定の `http://127.0.0.1:8002` を使います．
5. 次のコマンドをそれぞれ別のターミナルで実行します．Webアプリで動画を開き，SAMで対象を指定します．輪郭候補が表示されれば推論サービスに接続できています．

```bash
.venv/bin/python scripts/serve_sam.py --config config/development.toml
.venv/bin/python scripts/ai_worker.py --config config/development.toml \
  --model sam3 --gpu-allocation-approved
```

状態の確認には `.venv/bin/python scripts/sam_runtime.py status --config config/development.toml` を使います．同じコマンドの `status` を `stop` に変えるとモデルを解放し，`resume` に変えるとSAMの受付を再開します．

配布ZIPにはツール側の連携コードと設定例を収録しています．モデル・GPU用Python環境・サードパーティのSAM3ソースは，利用するLinux環境で別途用意してください．

## GPUを使わずに模擬推論を確認する

次のコマンドで，一時データを使った模擬推論のテストを実行できます．通常のWeb画面のSAMボタンは実SAM3に接続します．

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_ai.py'
```
