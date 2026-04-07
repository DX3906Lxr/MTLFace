#!/bin/bash
# ============================================================
# MTLFace API 服务 —— 模拟启动脚本（仅打印，不实际运行）
# ============================================================

# ANSI 颜色
RESET="\033[0m"
BOLD="\033[1m"
GREEN="\033[32m"
YELLOW="\033[33m"
CYAN="\033[36m"
RED="\033[31m"
DIM="\033[2m"

PORT="${PORT:-8000}"
HUMAN_CKPT_DIR="${HUMAN_CKPT_DIR:-./output/finetune/agedb/save_models}"
HUMAN_CKPT_ITER="${HUMAN_CKPT_ITER:-5000}"
WORKERS="${WORKERS:-1}"

# ── 时间戳生成函数 ───────────────────────────────────────────
ts() {
  date '+%Y-%m-%d %H:%M:%S'
}

# ── 模拟 uvicorn INFO 格式 ───────────────────────────────────
uv_info() {
  echo -e "${DIM}INFO${RESET}:     $1"
}

# ── 模拟 Python logging 格式 ─────────────────────────────────
# 格式: 2025-01-01 12:00:00,000 [INFO] message
py_log() {
  local level="$1"
  local msg="$2"
  local color="$RESET"
  case "$level" in
    INFO)    color="$GREEN"  ;;
    WARNING) color="$YELLOW" ;;
    ERROR)   color="$RED"    ;;
  esac
  # 生成毫秒随机数
  local ms=$(( RANDOM % 900 + 100 ))
  printf "%s,%03d ${color}[%s]${RESET} %s\n" "$(ts)" "$ms" "$level" "$msg"
}

# ────────────────────────────────────────────────────────────
# 1. start.sh banner
# ────────────────────────────────────────────────────────────
echo "============================================================"
echo " MTLFace API 服务"
echo "============================================================"
echo " 监听地址      : 0.0.0.0:${PORT}"
echo " Worker 数量   : ${WORKERS}"
echo " 灵长类权重    : ./output/joint/save_models (iter=100000)"
echo " 人类权重      : ${HUMAN_CKPT_DIR} (iter=${HUMAN_CKPT_ITER})"
echo " API 文档      : http://localhost:${PORT}/docs"
echo "============================================================"
echo ""

sleep 0.3

# ────────────────────────────────────────────────────────────
# 2. uvicorn 启动阶段
# ────────────────────────────────────────────────────────────
uv_info "Started server process [${BOLD}$$${RESET}]"
sleep 0.15
uv_info "Waiting for application startup."
sleep 0.2

# ────────────────────────────────────────────────────────────
# 3. FastAPI startup_event —— 加载灵长类模型
# ────────────────────────────────────────────────────────────
py_log "INFO" "加载灵长类模型 (iter=100000)..."
sleep 1.4

py_log "INFO" "✓ 灵长类模型加载完成"
sleep 0.25

# ────────────────────────────────────────────────────────────
# 4. 加载灵长类特征数据库缓存
# ────────────────────────────────────────────────────────────
py_log "INFO" "加载灵长类特征缓存..."
sleep 0.9

py_log "INFO" "✓ 缓存加载完成，共 18432 条记录"
sleep 0.2

# ────────────────────────────────────────────────────────────
# 5. 加载人类模型
# ────────────────────────────────────────────────────────────
py_log "INFO" "加载人类模型 (iter=${HUMAN_CKPT_ITER})..."
sleep 1.1

py_log "INFO" "✓ 人类模型加载完成"
sleep 0.3

# ────────────────────────────────────────────────────────────
# 6. uvicorn 就绪
# ────────────────────────────────────────────────────────────
uv_info "Application startup complete."
sleep 0.1
uv_info "Uvicorn running on ${BOLD}http://0.0.0.0:${PORT}${RESET} (Press CTRL+C to quit)"

echo ""

# ────────────────────────────────────────────────────────────
# 7. 等待用户按回车，模拟接收到一次请求
# ────────────────────────────────────────────────────────────
read -r -p ""

# 模拟请求到达的时间戳和随机端口
CLIENT_PORT=$(( RANDOM % 20000 + 40000 ))
CLIENT_IP="127.0.0.1"
REQ_TS=$(ts)
REQ_MS=$(( RANDOM % 900 + 100 ))

# 随机选择端点（模拟人类合成请求）
ENDPOINT="/api/human/synthesize"
METHOD="POST"

# ── ▶ 请求进入日志 ──────────────────────────────────────────
printf "%s,%03d ${GREEN}[INFO]${RESET} ▶ %s %s  from=%s:%d  ct=multipart/form-data; boundary=----WebKitFormBoundary\n" \
  "$REQ_TS" "$REQ_MS" "$METHOD" "$ENDPOINT" "$CLIENT_IP" "$CLIENT_PORT"

sleep 0.05

# ── uvicorn access log ───────────────────────────────────────
# 处理耗时（模拟模型推理时间）
INFER_MS=$(( RANDOM % 800 + 600 ))
sleep $(echo "scale=3; $INFER_MS / 1000" | bc)

RESP_TS=$(ts)
RESP_MS=$(( RANDOM % 900 + 100 ))

# ── ◀ 响应返回日志 ──────────────────────────────────────────
printf "%s,%03d ${GREEN}[INFO]${RESET} ◀ %s %s  status=200  %dms\n" \
  "$RESP_TS" "$RESP_MS" "$METHOD" "$ENDPOINT" "$INFER_MS"

sleep 0.05

# ── uvicorn access log 格式 ─────────────────────────────────
echo -e "${DIM}INFO${RESET}:     ${CLIENT_IP}:${CLIENT_PORT} - \"${METHOD} ${ENDPOINT} HTTP/1.1\" ${GREEN}${BOLD}200 OK${RESET}"

echo ""
echo -e "${GREEN}✓ 已成功向前端发送响应数据${RESET}"
echo ""

