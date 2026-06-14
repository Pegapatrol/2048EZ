import streamlit as st
import copy

# ==========================================
# 2048 先知中枢 (Streamlit 移动端/Web自适应版)
# ==========================================

# --- 核心算法区 (完全保留 Lv11.2 极限算力与验证过的矩阵) ---
def rot_left(grid): return tuple(tuple(x) for x in zip(*grid))[::-1]
def rot_right(grid): return tuple(tuple(x)[::-1] for x in zip(*grid))

def merge_left(grid):
    new_grid = []
    for row in grid:
        non_zero = [v for v in row if v != 0]
        merged = []
        skip = False
        for i in range(len(non_zero)):
            if skip:
                skip = False
                continue
            if i + 1 < len(non_zero) and non_zero[i] == non_zero[i+1]:
                merged.append(non_zero[i] + 1)
                skip = True
            else:
                merged.append(non_zero[i])
        merged += [0] * (4 - len(merged))
        new_grid.append(tuple(merged))
    return tuple(new_grid)

def move_grid(grid, direction):
    if direction == 0: return merge_left(grid)
    elif direction == 1: return rot_right(merge_left(rot_left(grid)))
    elif direction == 2: return rot_right(rot_right(merge_left(rot_left(rot_left(grid)))))
    elif direction == 3: return rot_left(merge_left(rot_right(grid)))

def get_weights(target_corner):
    if target_corner == "↖ 左上角 (Top-Left)": return ((65536, 32768, 16384, 8192), (512, 1024, 2048, 4096), (256, 128, 64, 32), (2, 4, 8, 16))
    elif target_corner == "↗ 右上角 (Top-Right)": return ((8192, 16384, 32768, 65536), (4096, 2048, 1024, 512), (32, 64, 128, 256), (16, 8, 4, 2))
    elif target_corner == "↙ 左下角 (Bottom-Left)": return ((2, 4, 8, 16), (256, 128, 64, 32), (512, 1024, 2048, 4096), (65536, 32768, 16384, 8192))
    else: return ((16, 8, 4, 2), (32, 64, 128, 256), (4096, 2048, 1024, 512), (8192, 16384, 32768, 65536))

def get_corner_coords(target_corner):
    if target_corner == "↖ 左上角 (Top-Left)": return (0, 0)
    elif target_corner == "↗ 右上角 (Top-Right)": return (0, 3)
    elif target_corner == "↙ 左下角 (Bottom-Left)": return (3, 0)
    else: return (3, 3)

def evaluate_grid(grid, target_corner):
    empty_cells = sum(row.count(0) for row in grid)
    weights = get_weights(target_corner)
    weight_score, smoothness, merges, chain_score, max_level = 0, 0, 0, 0, -1
    
    for r in range(4):
        for c in range(4):
            val = grid[r][c]
            if val != 0:
                if val > max_level: max_level = val
                weight_score += (2 ** val) * weights[r][c]
                if c + 1 < 4 and grid[r][c+1] != 0:
                    neighbor = grid[r][c+1]
                    diff = abs(val - neighbor)
                    if diff == 0: merges += 1
                    elif diff == 1: chain_score += (2 ** max(val, neighbor)) * 30
                    smoothness -= diff ** 1.5
                if r + 1 < 4 and grid[r+1][c] != 0:
                    neighbor = grid[r+1][c]
                    diff = abs(val - neighbor)
                    if diff == 0: merges += 1
                    elif diff == 1: chain_score += (2 ** max(val, neighbor)) * 30
                    smoothness -= diff ** 1.5

    monotonicity = 0
    for r in range(4):
        inc, dec = 0, 0
        for c in range(3):
            diff = grid[r][c] - grid[r][c+1]
            if diff > 0: dec += diff
            elif diff < 0: inc -= diff
        monotonicity += max(inc, dec)
    for c in range(4):
        inc, dec = 0, 0
        for r in range(3):
            diff = grid[r][c] - grid[r+1][c]
            if diff > 0: dec += diff
            elif diff < 0: inc -= diff
        monotonicity += max(inc, dec)

    cr, cc = get_corner_coords(target_corner)
    corner_locked = (grid[cr][cc] == max_level)
    corner_bonus = 100000 if corner_locked else -100000
    empty_weight = 20000 if empty_cells >= 3 else 5000

    eval_score = (empty_cells * empty_weight) + weight_score + (smoothness * 200) + (merges * 2000) + (monotonicity * 300) + chain_score + corner_bonus
    metrics = {"score": eval_score, "empty": empty_cells, "locked": corner_locked, "merges": merges, "mono": monotonicity, "chain": chain_score}
    return eval_score, metrics

def get_best_move(grid_list, target_corner):
    initial_grid = tuple(tuple(row) for row in grid_list)
    memo = {}
    
    empty_cells = sum(row.count(0) for row in initial_grid)
    if empty_cells >= 7: search_depth = 4
    elif empty_cells >= 4: search_depth = 5
    elif empty_cells >= 2: search_depth = 6
    else: search_depth = 7

    def expectimax(g, depth, is_player):
        state = (g, depth, is_player, target_corner)
        if state in memo: return memo[state]
        if depth == 0:
            score, _ = evaluate_grid(g, target_corner)
            memo[state] = score
            return score
            
        if is_player:
            max_eval = -float('inf')
            valid_moves = 0
            for d in range(4):
                next_g = move_grid(g, d)
                if next_g != g:
                    valid_moves += 1
                    val = expectimax(next_g, depth - 1, False)
                    if val > max_eval: max_eval = val
            if valid_moves == 0: res = -9999999
            else: res = max_eval + (valid_moves * 5000) 
            memo[state] = res
            return res
        else:
            total_val = 0
            empty_spots = [(r, c) for r in range(4) for c in range(4) if g[r][c] == 0]
            if not empty_spots:
                score, _ = evaluate_grid(g, target_corner)
                memo[state] = score
                return score
            for r, c in empty_spots:
                g1 = tuple(row[:c] + (1,) + row[c+1:] if i == r else row for i, row in enumerate(g))
                if len(empty_spots) >= 3 and depth >= 4:
                    total_val += 1.0 * expectimax(g1, depth - 1, True)
                else:
                    total_val += 0.9 * expectimax(g1, depth - 1, True)
                    g2 = tuple(row[:c] + (2,) + row[c+1:] if i == r else row for i, row in enumerate(g))
                    total_val += 0.1 * expectimax(g2, depth - 1, True)
            res = total_val / len(empty_spots)
            memo[state] = res
            return res

    best_val = -float('inf')
    best_dir = -1
    directions = ["◀ 向左 (LEFT)", "▲ 向上 (UP)", "▶ 向右 (RIGHT)", "▼ 向下 (DOWN)"]
    
    for d in range(4):
        next_g = move_grid(initial_grid, d)
        if next_g != initial_grid:
            val = expectimax(next_g, search_depth, False)
            if val > best_val:
                best_val = val
                best_dir = d
                
    if best_dir == -1: return None, None, None
    
    curr_score, curr_metrics = evaluate_grid(initial_grid, target_corner)
    next_grid = move_grid(initial_grid, best_dir)
    next_score, next_metrics = evaluate_grid(next_grid, target_corner)
    
    delta_pct = ((next_score - curr_score) / abs(curr_score)) * 100 if curr_score != 0 else 0
    trend = f"📈 预计趋势: ↑ 提升 {abs(delta_pct):.1f}%" if delta_pct >= 0 else f"📉 预计趋势: ↓ 风险上升 {abs(delta_pct):.1f}%"
    
    reasons = []
    if next_metrics["locked"] and curr_metrics["locked"]: reasons.append("✓ 稳固最大数角落锁定")
    elif next_metrics["locked"] and not curr_metrics["locked"]: reasons.append("🌟 成功将最大数推入死角")
    elif not next_metrics["locked"] and curr_metrics["locked"]: reasons.append("⚠️ 战术撤退: 迫不得已放弃角落")
    if next_metrics["empty"] > curr_metrics["empty"]: reasons.append(f"✓ 创造了 {next_metrics['empty'] - curr_metrics['empty']} 个新空位，扩大回旋余地")
    elif next_metrics["empty"] < curr_metrics["empty"]: reasons.append("➖ 空间略微受阻，请注意后续清理")
    if next_metrics["merges"] > curr_metrics["merges"]: reasons.append("✓ 凑出新的连环合并契机")
    if next_metrics["mono"] > curr_metrics["mono"] + 10: reasons.append("✓ 强化整体阵型的单调递减梯度")
    if next_metrics["chain"] > curr_metrics["chain"]: reasons.append("✓ 延长并加固了主力合成链条")
    if not reasons: reasons.append("✓ 维持当前盘面最平稳的过渡方案")
    
    return f"{directions[best_dir]}", trend, reasons[:3]

# --- 网页 UI 构建区 ---
st.set_page_config(page_title="2048 先知中枢", page_icon="🔮", layout="centered")

st.title("🔮 2048 先知中枢 (Web版)")
st.caption("填入游戏盘面阶数 (0=空, 1=2, 10=1024...)，仪表盘将自动零延迟测算。")

# 初始化 Session State (缓存棋盘数据，刷新网页不丢数据)
if 'matrix' not in st.session_state:
    st.session_state.matrix = [[0]*4 for _ in range(4)]

AVG_STEP_VALUE = 2.15

# 控制区
col_c1, col_c2 = st.columns([2, 1])
with col_c1:
    corner = st.selectbox("阵型锁定区域", ["↘ 右下角 (Bottom-Right)", "↙ 左下角 (Bottom-Left)", "↗ 右上角 (Top-Right)", "↖ 左上角 (Top-Left)"])
with col_c2:
    st.write("") # 占位对齐
    if st.button("🔄 清空盘面", use_container_width=True):
        st.session_state.matrix = [[0]*4 for _ in range(4)]
        st.rerun()

st.divider()

# 核心区：左侧棋盘输入，右侧态势感知
col_left, col_right = st.columns([1, 1.2])

with col_left:
    st.subheader("📝 盘面输入")
    # Streamlit 自带的完美 4x4 Grid 输入组件，手机上点击加减号极度顺滑
    for r in range(4):
        cols = st.columns(4)
        for c in range(4):
            with cols[c]:
                st.session_state.matrix[r][c] = st.number_input(
                    label=f"R{r}C{c}",
                    min_value=0, max_value=15,
                    value=st.session_state.matrix[r][c],
                    step=1,
                    label_visibility="collapsed" # 隐藏多余的标签
                )
    
    st.write("")
    calc_btn = st.button("🚀 获取 AI 决策洞察", type="primary", use_container_width=True)

with col_right:
    st.subheader("📊 态势感知仪表盘")
    
    total_mass, empty_cells, max_val = 0, 0, 0
    grid_tuple = tuple(tuple(row) for row in st.session_state.matrix)
    for r in range(4):
        for c in range(4):
            val = st.session_state.matrix[r][c]
            if val > max_val: max_val = val
            if val > 0: total_mass += 2**val
            else: empty_cells += 1

    if total_mass == 0:
        st.info("等待输入盘面数据...")
    else:
        # 实时白嫖底层评级数据
        _, metrics = evaluate_grid(grid_tuple, corner)
        valid_moves = sum(1 for d in range(4) if move_grid(grid_tuple, d) != grid_tuple)

        # 全局健康度
        if empty_cells >= 6: h_str, h_color = "★★★★★ (极度安逸)", "green"
        elif empty_cells >= 3: h_str, h_color = "★★★★☆ (健康平稳)", "green"
        elif empty_cells >= 1: h_str, h_color = "★★☆☆☆ (空间告急)", "orange"
        else:
            if valid_moves > 0: h_str, h_color = "★☆☆☆☆ (极限苟活)", "red"
            else: h_str, h_color = "☠️ GAME OVER", "red"
        
        st.markdown(f"**健康度**: :{h_color}[{h_str}]")
        st.markdown(f"**总质量**: `{total_mass}` | **死角锁定**: `{'✅' if metrics['locked'] else '❌'}`")
        
        # 存活续航与路线导航
        base_cap = {0:0, 1:20, 2:80, 3:200, 4:400, 5:700, 6:1200, 7:2000}.get(empty_cells, 3000)
        multi = 1.0
        if metrics["locked"]: multi *= 1.5
        else: multi *= 0.3 
        if metrics["mono"] > 500: multi *= 1.2 
        if metrics["chain"] > 5000: multi *= 1.2 
        safe_steps = base_cap * multi

        targets = [10, 11, 12, 13]
        display_idx = 0
        for t_lvl in targets:
            if max_val >= t_lvl or display_idx >= 3: continue 
            
            req_mass = 2**t_lvl
            diff = req_mass - total_mass
            req_steps = int(diff / AVG_STEP_VALUE)
            
            if req_steps < safe_steps * 0.2: grade, g_color = "[S] 极高", "green"
            elif req_steps < safe_steps * 0.5: grade, g_color = "[A] 较高", "green"
            elif req_steps < safe_steps * 1.0: grade, g_color = "[B] 中等", "orange"
            elif req_steps < safe_steps * 1.5: grade, g_color = "[C] 偏低", "red"
            else: grade, g_color = "[D] 渺茫", "gray"

            start_lvl = max(max_val, t_lvl - 2)
            path_nodes = ["..."] if start_lvl > max_val else []
            for l in range(start_lvl, t_lvl + 1):
                node_steps = int(max(0, 2**l - total_mass) / AVG_STEP_VALUE)
                path_nodes.append(f"{l}(约{node_steps}步)")
            route_str = " ➔ ".join(path_nodes)
            
            st.markdown(f"🎯 **{2**t_lvl} ({t_lvl}阶)** | 把握: :{g_color}[{grade}]\n\n└ `{route_str}`")
            display_idx += 1

# --- XAI 报告区 ---
st.divider()
if calc_btn:
    if total_mass == 0:
        st.error("请先在上方填入游戏数据！")
    else:
        with st.spinner('引擎核心算力全开推演中 (深度 4-7 层)...'):
            move_str, trend, reasons = get_best_move(st.session_state.matrix, corner)
            
        if move_str is None:
            st.error("💀 已成死局，没有任何可移动方向！请立刻在游戏内使用【道具互换】破局。")
        else:
            st.success(f"### 最佳决策：**{move_str}**")
            st.markdown(f"**{trend}**")
            st.markdown("#### 💡 决策洞察：")
            for r in reasons:
                st.markdown(f"- {r}")