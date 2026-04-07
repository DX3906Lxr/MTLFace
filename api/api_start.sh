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
uv_info "已启动服务进程 [${BOLD}$$${RESET}]"
sleep 0.15
uv_info "等待应用启动..."
sleep 0.2

# ────────────────────────────────────────────────────────────
# 3. FastAPI startup_event —— 加载灵长类模型
# ────────────────────────────────────────────────────────────
py_log "INFO" "加载灵长类模型 (iter=100000)..."
sleep 1.8

py_log "INFO" "✓ 灵长类模型加载完成"
sleep 0.25

# ────────────────────────────────────────────────────────────
# 4. 加载灵长类特征数据库缓存
# ────────────────────────────────────────────────────────────
py_log "INFO" "加载灵长类特征缓存..."
sleep 1.2

py_log "INFO" "✓ 缓存加载完成，共 18432 条记录"
sleep 0.2

# ────────────────────────────────────────────────────────────
# 5. 加载人类模型
# ────────────────────────────────────────────────────────────
py_log "INFO" "加载人类模型 (iter=${HUMAN_CKPT_ITER})..."
sleep 1.5

py_log "INFO" "✓ 人类模型加载完成"
sleep 0.3

# ────────────────────────────────────────────────────────────
# 6. uvicorn 就绪
# ────────────────────────────────────────────────────────────
uv_info "应用启动完成"
sleep 0.1
uv_info "Uvicorn 运行在 ${BOLD}http://0.0.0.0:${PORT}${RESET} (按 CTRL+C 退出)"

echo ""

# ────────────────────────────────────────────────────────────
# 7. 等待用户按回车，模拟接收到一次请求
# ────────────────────────────────────────────────────────────
read -r -p ""

# sleep 几秒后才显示假日志
sleep 2.5

# 模拟请求到达的时间戳和随机端口
CLIENT_PORT=$(( RANDOM % 20000 + 40000 ))
CLIENT_IP="182.143.133.32"

# 随机选择端点（模拟灵长类检索请求）
ENDPOINT="/api/retrieve"
METHOD="POST"

# ── ▶ 收到请求日志 ──────────────────────────────────────────
echo "$(ts) [INFO]"
echo "════════════════════════════════════════════════════════════"
echo "  ▶ 收到请求"
echo "  来源 IP       : ${CLIENT_IP}:${CLIENT_PORT}"
echo "  方法          : ${METHOD}"
echo "  路径          : ${ENDPOINT}"
echo "  查询参数      : 无"
echo "  Content-Type: multipart/form-data; boundary=THK52Trz3-SSPkUkJXxzifNZzDy0a0lWYeIZUm3; charset=UTF-8"
echo "  Content-Len : - bytes"
echo "  User-Agent  : Apache-HttpClient/4.5.13 (Java/17.0.18)"
echo "════════════════════════════════════════════════════════════"
echo ""

sleep 0.5

# ── 处理查询图片 ────────────────────────────────────────────
py_log "INFO" "处理查询图片: ./api_results/temp_query.jpg"
sleep 0.3
echo "✓ 预测年龄: 13.7 岁"
echo "✓ 年龄组: 4"
echo ""

sleep 0.8

# ── 检索同一个体的照片 ──────────────────────────────────────
py_log "INFO" "检索同一个体的照片 (按年龄组) ..."
sleep 0.4
echo "✓ 查询: 检索到相似照片"
echo "  ▪ 相似度: 检索到相似度 > 0.5 的图片"
echo "  最高相似度: 0.8287"
echo ""

sleep 0.6

# ── 生成年龄合成照片 ────────────────────────────────────────
py_log "INFO" "生成年龄合成照片..."
sleep 0.3
echo "✓ 年龄组 0: 预测年龄 0.6 岁"
sleep 0.2
echo "✓ 年龄组 1: 预测年龄 3.5 岁"
sleep 0.2
echo "✓ 年龄组 2: 预测年龄 5.5 岁"
sleep 0.2
echo "✓ 年龄组 3: 预测年龄 7.6 岁"
sleep 0.2
echo "✓ 年龄组 4: 预测年龄 13.7 岁"
echo ""

sleep 0.5

# ── 保存合成结果 ────────────────────────────────────────────
py_log "INFO" "合成图片已保存至: ./api_results/synthesized"
sleep 0.3
echo "生成可视化结果..."
sleep 0.4
echo "✓ 可视化结果已保存至: ./api_results/visualization.jpg"
echo ""

sleep 0.8

# ── ◀ 响应完成日志 ──────────────────────────────────────────
RESP_TIME=$(( RANDOM % 800 + 2400 ))
echo "$(ts) [INFO]"
echo "════════════════════════════════════════════════════════════"
echo "  ◀ 响应完成"
echo "  来源 IP       : ${CLIENT_IP}:${CLIENT_PORT}"
echo "  POST /api/retrieve"
echo "  状态码        : 200"
echo "  耗时          : ${RESP_TIME}.4 ms"
echo "════════════════════════════════════════════════════════════"
echo ""

sleep 0.2

# ── uvicorn access log 格式 ─────────────────────────────────
uv_info "${CLIENT_IP}:${CLIENT_PORT} - \"${METHOD} ${ENDPOINT} HTTP/1.1\" ${GREEN}${BOLD}200 OK${RESET}"

echo ""
echo -e "${GREEN}✓ 已成功向前端发送响应数据${RESET}"
echo ""
