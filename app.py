import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
import heapq
import time

st.set_page_config(layout="wide", page_title="Food Delivery Optimization Demo")

# ---------------- ALGORITHMS ----------------
def dijkstra(graph, start):
    pq = [(0, start)]
    dist = {node: float('inf') for node in graph}
    dist[start] = 0

    while pq:
        d, node = heapq.heappop(pq)
        
        if d > dist[node]: continue

        for nei, wt in graph[node]:
            if dist[nei] > d + wt:
                dist[nei] = d + wt
                heapq.heappush(pq, (dist[nei], nei))

    return dist

def run_dijkstra_all(graph, locations):
    dist_all = {}
    for loc in locations:
        dist_all[loc] = dijkstra(graph, loc)
    return dist_all

def delivery_cost(agent, order, dist_all):
    r = order['restaurant']
    c = order['customer']
    return dist_all[agent["restaurant"]][r] + dist_all[r][c]

def busy_time(agent, order, dist_all):
    r = order['restaurant']
    c = order['customer']
    return (dist_all[agent["restaurant"]][r] +
            dist_all[r][c] +
            dist_all[c][agent["restaurant"]])

def run_fcfs(agents, orders, dist_all):
    agent_time = {a["id"]: 0 for a in agents}
    assignment = []
    total_delivery_time = 0

    for order in orders:
        agent_id = min(agent_time, key=agent_time.get)
        agent = next(a for a in agents if a["id"] == agent_id)

        cost = delivery_cost(agent, order, dist_all)
        btime = busy_time(agent, order, dist_all)

        assignment.append((order["id"], agent_id, cost))
        agent_time[agent_id] += btime
        total_delivery_time += cost

    return assignment, total_delivery_time

def run_dp(agents, orders, dist_all):
    memo = {}

    def dp(i, agent_time_tuple):
        if i == len(orders):
            return 0

        key = (i, agent_time_tuple)
        if key in memo:
            return memo[key]

        ans = float('inf')
        agent_time_dict = dict(agent_time_tuple)

        for agent in agents:
            aid = agent["id"]
            cost = delivery_cost(agent, orders[i], dist_all)
            btime = busy_time(agent, orders[i], dist_all)

            new_agent_time = agent_time_dict.copy()
            new_agent_time[aid] += btime
            
            new_tuple = tuple(sorted(new_agent_time.items()))
            ans = min(ans, cost + dp(i + 1, new_tuple))

        memo[key] = ans
        return ans

    def dp_assign(i, agent_time_tuple):
        if i == len(orders):
            return []

        best = float('inf')
        best_choice = None
        agent_time_dict = dict(agent_time_tuple)

        for agent in agents:
            aid = agent["id"]
            cost = delivery_cost(agent, orders[i], dist_all)
            btime = busy_time(agent, orders[i], dist_all)

            new_agent_time = agent_time_dict.copy()
            new_agent_time[aid] += btime
            
            new_tuple = tuple(sorted(new_agent_time.items()))
            total = cost + dp(i + 1, new_tuple)

            if total < best:
                best = total
                best_choice = (aid, cost, new_tuple)

        aid, cost, best_new_tuple = best_choice
        return [(orders[i]["id"], aid, cost)] + dp_assign(i + 1, best_new_tuple)

    init_tuple = tuple((a["id"], 0) for a in agents)
    min_cost = dp(0, init_tuple)
    assignment = dp_assign(0, init_tuple)
    
    return assignment, min_cost

def run_backtracking(agents, orders, dist_all):
    best_bt = {'val': float('inf')}
    best_bt_assign = {'val': []}

    def backtrack(i, agent_time, current, assign):
        if i == len(orders):
            if current < best_bt['val']:
                best_bt['val'] = current
                best_bt_assign['val'] = assign[:]
            return

        for agent in agents:
            aid = agent["id"]
            cost = delivery_cost(agent, orders[i], dist_all)
            btime = busy_time(agent, orders[i], dist_all)

            new_agent_time = agent_time.copy()
            new_agent_time[aid] += btime

            backtrack(
                i + 1,
                new_agent_time,
                current + cost,
                assign + [(orders[i]["id"], aid, cost)]
            )

    init_agent_time = {a["id"]: 0 for a in agents}
    backtrack(0, init_agent_time, 0, [])
    
    return best_bt_assign['val'], best_bt['val']

# ---------------- UI AND MAIN ----------------

st.title("🍔 Food Delivery Route Optimization Demo")
st.markdown("Comparing FCFS vs. DP vs. BackTracking for optimal assignments.")

# Default Data Sets
default_locations = ['A', 'B', 'C', 'D', 'E', 'F', 'R1', 'R2']
default_roads = [
    ('R1', 'A', 2), ('A', 'B', 2), ('B', 'C', 2), 
    ('C', 'D', 2), ('D', 'E', 2), ('E', 'F', 2), 
    ('F', 'R2', 2), ('R1', 'C', 4), ('R2', 'D', 3),
    ('B', 'E', 3)
]
default_agents = [
    {"id": "A1", "restaurant": "R1"},
    {"id": "A2", "restaurant": "R2"}
]
default_orders = [
    {"id": 1, "customer": "A", "restaurant": "R1"},
    {"id": 2, "customer": "F", "restaurant": "R1"},
    {"id": 3, "customer": "D", "restaurant": "R2"},
    {"id": 4, "customer": "B", "restaurant": "R2"}
]

# Create Graph
graph = {loc: [] for loc in default_locations}
for u, v, w in default_roads:
    graph[u].append((v, w))
    graph[v].append((u, w))

col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("Interactive Map")
    G = nx.Graph()
    for u, v, w in default_roads:
        G.add_edge(u, v, weight=w)
    
    # Plot using map layout
    fig, ax = plt.subplots(figsize=(6, 4))
    pos = nx.spring_layout(G, seed=42)
    nx.draw(G, pos, ax=ax, with_labels=True, node_color='lightblue', node_size=600, font_weight='bold')
    labels = nx.get_edge_attributes(G, 'weight')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=labels, ax=ax)
    st.pyplot(fig)
    
    with st.expander("Show Raw Input Data"):
        st.write("**Agents:**", default_agents)
        st.write("**Orders:**", default_orders)

with col2:
    st.subheader("Run Algorithms & Compare")
    if st.button("Start Simulation", type="primary"):
        with st.spinner("Precomputing shortest paths via Dijkstra..."):
            time.sleep(0.5)
            dist_all = run_dijkstra_all(graph, default_locations)
        
        c1, c2, c3 = st.columns(3)
        
        # FCFS
        fcfs_assign, fcfs_cost = run_fcfs(default_agents, default_orders, dist_all)
        with c1:
            st.metric(label="FCFS Total Cost", value=fcfs_cost)
            st.markdown("#### FCFS Assignment")
            for oid, aid, cost in fcfs_assign:
                st.write(f"📦 Order {oid} -> **{aid}** (Cost: {cost})")
                
        # DP
        dp_assign_res, dp_cost = run_dp(default_agents, default_orders, dist_all)
        with c2:
            st.metric(label="DP Model Total Cost", value=dp_cost, delta=fcfs_cost - dp_cost, delta_color="normal")
            st.markdown("#### DP Assignment")
            for oid, aid, cost in dp_assign_res:
                st.write(f"📦 Order {oid} -> **{aid}** (Cost: {cost})")
                
        # Backtracking
        st.toast("Running Backtracking approach...", icon="⚠️")
        bt_assign_res, bt_cost = run_backtracking(default_agents, default_orders, dist_all)
        with c3:
            st.metric(label="Backtracking Cost", value=bt_cost, delta=fcfs_cost - bt_cost, delta_color="normal")
            st.markdown("#### BT Assignment")
            for oid, aid, cost in bt_assign_res:
                st.write(f"📦 Order {oid} -> **{aid}** (Cost: {cost})")
                
        st.success("Simulation Complete! Notice how DP and Backtracking yield much faster delivery times than FCFS.")
