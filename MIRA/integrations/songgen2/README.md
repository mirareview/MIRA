# SongGeneration2 resident API

在单独的 Python 环境中安装 SongGeneration2 项目、依赖及 `songgeneration_v2_large` 权重，并安装 `fastapi` 和 `uvicorn`。控制器与该服务需要能访问相同的音频输出路径。

```bash
export SONGGENERATION2_PROJECT_DIR=/absolute/path/to/SongGeneration
/path/to/songgen/python integrations/songgen2/songgen2_api_server.py \
  --ckpt-path "$SONGGENERATION2_PROJECT_DIR/songgeneration_v2_large" --port 8011
```

在控制器的 `.env` 中设置 `SONGGENERATION2_API_URL=http://127.0.0.1:8011`。健康端点 `/health` 返回 `model_loaded` 和 `ckpt_path`。

默认生成时长为 90 秒，采用原生随机采样。服务与 MusicFlamingo 评分器使用独立的 Python 环境。
