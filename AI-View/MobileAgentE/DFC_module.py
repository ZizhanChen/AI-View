import json
import subprocess
import networkx as nx
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Any, Set, Tuple
from dataclasses import dataclass
import os
from collections import deque


@dataclass
class IntentParameter:
    name: str
    type: str
    description: str


@dataclass
class Intent:
    name: str
    description: str
    applicable_page: str
    parameters: List[IntentParameter]
    example_adb_cmd: str


class OptimizedAppIntentManager:
    def __init__(self, package_name: str):
        self.package_name = package_name
        self.raw_graph = nx.MultiDiGraph()  # 原始图（可能包含环）
        self.acyclic_graph = nx.MultiDiGraph()  # 无环图
        self.condensed_graph = nx.MultiDiGraph()  # 压缩后的图
        self.intents: Dict[str, Intent] = {}
        self.pages: Set[str] = set()
        self.scc_mapping: Dict[str, str] = {}  # 节点到SCC代表的映射

    def load_intents(self, intents_data: List[Dict]):
        """Load intents from data dictionary"""
        for intent_data in intents_data:
            parameters = [
                IntentParameter(
                    name=param['name'],
                    type=param['type'],
                    description=param['description']
                ) for param in intent_data['parameters']
            ]

            intent = Intent(
                name=intent_data['name'],
                description=intent_data['description'],
                applicable_page=intent_data['applicable_page'],
                parameters=parameters,
                example_adb_cmd=intent_data['example_adb_cmd']
            )

            self.intents[intent.name] = intent
            self.pages.add(intent.applicable_page)

        self.build_raw_graph()
        self.optimize_graph()

    def build_raw_graph(self):
        """Build raw graph with pages as nodes and intents as edges (may contain cycles)"""
        # Add all pages as nodes
        for page in self.pages:
            self.raw_graph.add_node(page, type='page')

        # Add intents as edges between pages
        for intent_name, intent in self.intents.items():
            source_page = intent.applicable_page
            target_page = self._infer_target_page(intent)

            self.raw_graph.add_edge(
                source_page,
                target_page,
                intent=intent_name,
                description=intent.description
            )

    def _infer_target_page(self, intent: Intent) -> str:
        """Infer target page based on intent type and description"""
        intent_name = intent.name
        current_page = intent.applicable_page
        description = intent.description.lower()

        # Common page transitions based on intent patterns
        if "click" in intent_name.lower() or "open" in description:
            if "news" in description or "article" in description:
                return "ArticlePage"
            elif "restaurant" in description:
                return "RestaurantPage"
            elif "product" in description:
                return "ProductPage"
            elif "playlist" in description:
                return "PlaylistPage"
            elif "video" in description:
                return "VideoPage"
            elif "channel" in description:
                return "ChannelPage"
            elif "trip" in description:
                return "TripPage"
            elif "favourite" in description or "favorite" in description:
                return "RestaurantPage"

        # Login/signup transitions
        if "login" in intent_name.lower():
            return "MainPage"
        elif "signup" in intent_name.lower() or "register" in intent_name.lower():
            return "MainPage"

        # Search transitions
        if "search" in intent_name.lower():
            if "restaurant" in description:
                return "SearchResultsPage"
            elif "product" in description:
                return "SearchResultsPage"
            else:
                return "SearchPage"

        # Default: stay on current page (self-loop)
        return current_page

    def remove_cycles_via_dfs(self) -> nx.MultiDiGraph:
        """
        Algorithm 1: Cycle Removal via DFS
        Remove cycles from the raw graph to create an acyclic graph
        """
        visited = {node: "unvisited" for node in self.raw_graph.nodes()}
        stack = []
        acyclic_graph = nx.MultiDiGraph()

        # Copy all nodes to acyclic graph
        for node in self.raw_graph.nodes():
            acyclic_graph.add_node(node, **self.raw_graph.nodes[node])

        def dfs_visit(u):
            visited[u] = "visiting"
            stack.append(u)

            for v in list(self.raw_graph.successors(u)):
                if visited[v] == "unvisited":
                    dfs_visit(v)
                elif visited[v] == "visiting":
                    # Cycle detected - remove edge (u, v)
                    print(f"Cycle detected: Removing edge ({u} -> {v})")
                    continue  # Skip adding this edge to acyclic graph
                else:
                    # visited[v] == "visited" - add edge normally
                    pass

                # Add edge to acyclic graph (unless it was a cycle edge)
                if not (visited[v] == "visiting" and v in stack):
                    for edge_data in self.raw_graph[u][v].values():
                        acyclic_graph.add_edge(u, v, **edge_data)

            stack.pop()
            visited[u] = "visited"

        # Start DFS from each unvisited node
        for node in self.raw_graph.nodes():
            if visited[node] == "unvisited":
                dfs_visit(node)

        return acyclic_graph

    def reduce_redundancy_via_scc(self, graph: nx.MultiDiGraph) -> Tuple[nx.MultiDiGraph, Dict[str, str]]:
        """
        Algorithm 2: Redundancy Reduction via SCC Condensation
        Condense strongly connected components to reduce redundancy
        """
        # Find all SCCs using Kosaraju's algorithm
        sccs = list(nx.strongly_connected_components(graph))

        # Create mapping from node to SCC representative
        node_to_scc = {}
        scc_representatives = {}

        for i, scc in enumerate(sccs):
            if len(scc) == 1:
                # Single node SCC - use the node itself as representative
                rep = next(iter(scc))
                scc_representatives[rep] = rep
                for node in scc:
                    node_to_scc[node] = rep
            else:
                # Multi-node SCC - choose a representative (the one with most connections)
                rep = max(scc, key=lambda node: graph.degree(node))
                scc_representatives[rep] = rep
                for node in scc:
                    node_to_scc[node] = rep

        # Create condensed graph
        condensed_graph = nx.MultiDiGraph()

        # Add SCC representative nodes
        for rep in scc_representatives.values():
            condensed_graph.add_node(rep, type='scc_representative')

        # Add edges between SCCs
        for u, v, edge_data in graph.edges(data=True):
            u_rep = node_to_scc[u]
            v_rep = node_to_scc[v]

            if u_rep != v_rep:
                # Only add edge if it connects different SCCs
                condensed_graph.add_edge(u_rep, v_rep, **edge_data)

        return condensed_graph, node_to_scc

    def find_shortest_path(self, source: str, target: str) -> List[str]:
        """
        Algorithm 3: Optimal Path Finding in DAG
        Find shortest path from source to target in the final DAG
        """
        if source not in self.condensed_graph.nodes() or target not in self.condensed_graph.nodes():
            return []

        # Get topological ordering
        try:
            topological_order = list(nx.topological_sort(self.condensed_graph))
        except nx.NetworkXError:
            # Graph may not be a DAG, fall back to BFS
            try:
                return nx.shortest_path(self.condensed_graph, source, target)
            except nx.NetworkXNoPath:
                return []

        # Initialize distances and predecessors
        dist = {node: float('inf') for node in self.condensed_graph.nodes()}
        pred = {node: None for node in self.condensed_graph.nodes()}
        dist[source] = 0

        # Process nodes in topological order
        for u in topological_order:
            if dist[u] != float('inf'):
                for v in self.condensed_graph.successors(u):
                    if dist[u] + 1 < dist[v]:
                        dist[v] = dist[u] + 1
                        pred[v] = u

        # Reconstruct path
        if dist[target] == float('inf'):
            return []  # No path exists

        path = []
        current = target
        while current is not None:
            path.append(current)
            current = pred[current]

        return list(reversed(path))

    def optimize_graph(self):
        """Apply all optimization algorithms to the graph"""
        print(f"Optimizing graph for {self.package_name}...")

        # Step 1: Remove cycles
        print("  Step 1: Removing cycles via DFS")
        self.acyclic_graph = self.remove_cycles_via_dfs()

        # Step 2: Reduce redundancy via SCC condensation
        print("  Step 2: Reducing redundancy via SCC condensation")
        self.condensed_graph, self.scc_mapping = self.reduce_redundancy_via_scc(self.acyclic_graph)

        print(f"  Optimization complete:")
        print(f"    Raw graph: {self.raw_graph.number_of_nodes()} nodes, {self.raw_graph.number_of_edges()} edges")
        print(
            f"    Acyclic graph: {self.acyclic_graph.number_of_nodes()} nodes, {self.acyclic_graph.number_of_edges()} edges")
        print(
            f"    Condensed graph: {self.condensed_graph.number_of_nodes()} nodes, {self.condensed_graph.number_of_edges()} edges")

    def get_available_intents(self, page: str) -> List[Intent]:
        """Get all intents available on a specific page"""
        return [
            intent for intent in self.intents.values()
            if intent.applicable_page == page
        ]

    def get_page_transitions(self, page: str, graph_type: str = "condensed") -> List[Dict[str, Any]]:
        """Get all possible transitions from a page in the specified graph"""
        if graph_type == "raw":
            graph = self.raw_graph
        elif graph_type == "acyclic":
            graph = self.acyclic_graph
        else:  # condensed
            graph = self.condensed_graph

        # Map page to its representative in the condensed graph if needed
        if graph_type == "condensed" and page in self.scc_mapping:
            page_rep = self.scc_mapping[page]
        else:
            page_rep = page

        if page_rep not in graph.nodes():
            return []

        transitions = []
        for source, target, data in graph.out_edges(page_rep, data=True):
            transitions.append({
                'source': source,
                'target': target,
                'intent': data.get('intent', 'unknown'),
                'description': data.get('description', '')
            })
        return transitions

    def visualize_graphs(self):
        """Visualize all three graph versions"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        graphs = [
            (self.raw_graph, "Raw Graph (May Contain Cycles)"),
            (self.acyclic_graph, "Acyclic Graph"),
            (self.condensed_graph, "Condensed Graph")
        ]

        for i, (graph, title) in enumerate(graphs):
            ax = axes[i]
            pos = nx.spring_layout(graph, k=2, iterations=50)

            # Draw nodes
            nx.draw_networkx_nodes(graph, pos, node_size=1000,
                                   node_color='lightblue', alpha=0.9, ax=ax)

            # Draw edges
            nx.draw_networkx_edges(graph, pos, alpha=0.7,
                                   arrows=True, arrowsize=15, edge_color='gray', ax=ax)

            # Add node labels
            nx.draw_networkx_labels(graph, pos, font_size=8, font_weight='bold', ax=ax)

            # Add edge labels (intent names)
            edge_labels = {(u, v): d.get('intent', '')
                           for u, v, d in graph.edges(data=True)}
            nx.draw_networkx_edge_labels(graph, pos, edge_labels,
                                         font_size=6, font_color='red', ax=ax)

            ax.set_title(f"{title}\n{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
            ax.axis('off')

        plt.tight_layout()
        plt.savefig(f"{self.package_name}_optimized_graphs.png", dpi=300, bbox_inches='tight')
        plt.show()

    def print_optimization_info(self):
        """Print detailed information about the optimization process"""
        print(f"\n=== Optimization Report for {self.package_name} ===")
        print(f"Raw Graph: {self.raw_graph.number_of_nodes()} nodes, {self.raw_graph.number_of_edges()} edges")
        print(
            f"Acyclic Graph: {self.acyclic_graph.number_of_nodes()} nodes, {self.acyclic_graph.number_of_edges()} edges")
        print(
            f"Condensed Graph: {self.condensed_graph.number_of_nodes()} nodes, {self.condensed_graph.number_of_edges()} edges")

        print(f"\nSCC Mapping:")
        for node, rep in self.scc_mapping.items():
            if node != rep:
                print(f"  {node} -> {rep}")

        print(f"\nShortest Path Examples:")
        nodes = list(self.condensed_graph.nodes())
        if len(nodes) >= 2:
            path = self.find_shortest_path(nodes[0], nodes[-1])
            if path:
                print(f"  {nodes[0]} -> {nodes[-1]}: {' -> '.join(path)}")
            else:
                print(f"  No path from {nodes[0]} to {nodes[-1]}")

    def get_intent_sequence_for_path(self, path: List[str]) -> List[Tuple[str, str]]:
        """Get the sequence of intents needed to follow a path"""
        intent_sequence = []

        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]

            # Find intent that connects u to v
            for intent_name, intent in self.intents.items():
                source_rep = self.scc_mapping.get(intent.applicable_page, intent.applicable_page)
                target_rep = self.scc_mapping.get(
                    self._infer_target_page(intent),
                    self._infer_target_page(intent)
                )

                if source_rep == u and target_rep == v:
                    intent_sequence.append((intent_name, intent.description))
                    break

        return intent_sequence


class MultiAppIntentManager:
    def __init__(self):
        self.app_managers: Dict[str, OptimizedAppIntentManager] = {}

    def load_app_from_json(self, json_data: Dict):
        """Load an app's intents from JSON data"""
        package_name = json_data['package_name']
        intents = json_data['intents']

        app_manager = OptimizedAppIntentManager(package_name)
        app_manager.load_intents(intents)
        self.app_managers[package_name] = app_manager

        print(f"Loaded and optimized app: {package_name} with {len(intents)} intents")
        return app_manager

    def load_apps_from_files(self, file_paths: List[str]):
        """Load multiple apps from JSON files"""
        for file_path in file_paths:
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    json_data = json.load(f)
                    self.load_app_from_json(json_data)
            else:
                print(f"Warning: File {file_path} not found")

    def get_app_manager(self, package_name: str) -> Optional[OptimizedAppIntentManager]:
        """Get app manager by package name"""
        return self.app_managers.get(package_name)

    def list_apps(self):
        """List all loaded apps"""
        print("\n=== Loaded Apps ===")
        for package_name, manager in self.app_managers.items():
            print(f"- {package_name}: {len(manager.intents)} intents, {len(manager.pages)} pages")

    def visualize_all_graphs(self):
        """Visualize graphs for all loaded apps"""
        for package_name, manager in self.app_managers.items():
            manager.visualize_graphs()

    def print_all_optimization_info(self):
        """Print optimization info for all loaded apps"""
        for package_name, manager in self.app_managers.items():
            manager.print_optimization_info()


class ADBIntentExecutor:
    def __init__(self, multi_app_manager: MultiAppIntentManager):
        self.multi_app_manager = multi_app_manager

    def execute_intent(self, package_name: str, intent_name: str, parameters: Dict[str, Any] = None) -> bool:
        """
        Execute an intent via ADB for a specific app
        """
        app_manager = self.multi_app_manager.get_app_manager(package_name)
        if not app_manager:
            print(f"Error: App '{package_name}' not found")
            return False

        if intent_name not in app_manager.intents:
            print(f"Error: Intent '{intent_name}' not found in app '{package_name}'")
            return False

        intent = app_manager.intents[intent_name]

        # Build ADB command
        cmd_parts = ["adb", "shell", "am", "broadcast", "-a", intent_name]

        # Add parameters
        if parameters:
            for param_name, param_value in parameters.items():
                # Find parameter type
                param_type = None
                for param in intent.parameters:
                    if param.name == param_name:
                        param_type = param.type
                        break

                if param_type is None:
                    print(f"Warning: Parameter '{param_name}' not found in intent '{intent_name}'")
                    continue

                # Add parameter based on type
                if param_type == "int":
                    cmd_parts.extend(["--ei", param_name, str(param_value)])
                elif param_type == "string":
                    cmd_parts.extend(["--es", param_name, str(param_value)])
                else:
                    cmd_parts.extend(["--es", param_name, str(param_value)])

        try:
            print(f"Executing for {package_name}: {' '.join(cmd_parts)}")
            result = subprocess.run(cmd_parts, capture_output=True, text=True, timeout=30)

            if result.returncode == 0:
                print("Intent executed successfully")
                if result.stdout:
                    print(f"Output: {result.stdout}")
                return True
            else:
                print(f"Error executing intent: {result.stderr}")
                return False

        except subprocess.TimeoutExpired:
            print("Error: ADB command timed out")
            return False
        except Exception as e:
            print(f"Error executing ADB command: {e}")
            return False

    def execute_path(self, package_name: str, source_page: str, target_page: str) -> bool:
        """
        Execute a sequence of intents to navigate from source to target page
        """
        app_manager = self.multi_app_manager.get_app_manager(package_name)
        if not app_manager:
            print(f"Error: App '{package_name}' not found")
            return False

        # Map pages to their SCC representatives
        source_rep = app_manager.scc_mapping.get(source_page, source_page)
        target_rep = app_manager.scc_mapping.get(target_page, target_page)

        # Find shortest path
        path = app_manager.find_shortest_path(source_rep, target_rep)
        if not path:
            print(f"No path found from {source_page} to {target_page}")
            return False

        print(f"Found path: {' -> '.join(path)}")

        # Get intent sequence for the path
        intent_sequence = app_manager.get_intent_sequence_for_path(path)
        if not intent_sequence:
            print(f"No intent sequence found for path")
            return False

        # Execute each intent in sequence
        print(f"Executing intent sequence:")
        for i, (intent_name, description) in enumerate(intent_sequence):
            print(f"  Step {i + 1}: {intent_name} - {description}")
            # For now, we execute without parameters. In a real scenario, we'd need to provide appropriate parameters
            success = self.execute_intent(package_name, intent_name)
            if not success:
                print(f"Failed to execute {intent_name}")
                return False

        return True


# Example usage
def main():
    # Initialize multi-app manager
    multi_app_manager = MultiAppIntentManager()

    # Example: Load restaurant app
    newpipe_app_data = {
    "package_name" : "org.schabi.newpipe",
    "intents" : [
        {
            "name": "CHANGE_TAB",
            "description": "Switch the tab on the main page.",
            "applicable_page": "MainPage",
            "parameters": [
            {"name": "TAB_INDEX", "type": "int", "description": "The index of the tab to switch to, 0 - Live, 1 - What's New, 2 - Subscription, 3 - Playlist."}
            ],
            "example_adb_cmd": "adb shell am broadcast -a CHANGE_TAB --ei TAB_INDEX \"2\""
        },
        {
            "name": "RELOAD",
            "description": "Reload the 'What's New' tab.",
            "applicable_page": "MainPage - 'What's New' tab",
            "parameters": [],
            "example_adb_cmd": "adb shell am broadcast -a RELOAD"
        },
        {
            "name": "SEARCH",
            "description": "Perform a search operation.",
            "applicable_page": "MainPage",
            "parameters": [
            {"name": "query", "type": "string", "description": "Search query string."},
            {"name": "content_filter", "type": "string", "description": "Filter type (e.g., videos, channels, playlists)."}
            ],
            "example_adb_cmd": "adb shell am broadcast -a SEARCH --es query \"123\" --es content_filter \"videos\""
        },
        {
            "name": "GET_INFO",
            "description": "Retrieve the current search result information.",
            "applicable_page": "SearchPage",
            "parameters": [],
            "example_adb_cmd": "adb shell am broadcast -a GET_INFO"
        },
        {
            "name": "LOAD_MORE",
            "description": "Load more search results.",
            "applicable_page": "SearchPage",
            "parameters": [],
            "example_adb_cmd": "adb shell am broadcast -a LOAD_MORE"
        },
        {
            "name": "CLICK_ITEM",
            "description": "Click a specific item in the search result list.",
            "applicable_page": "SearchPage",
            "parameters": [
            {"name": "index", "type": "string", "description": "The index of the item to click."}
            ],
            "example_adb_cmd": "adb shell am broadcast -a CLICK_ITEM --es index \"0\""
        },
        {
            "name": "ADD_TO_PLAYLIST",
            "description": "Add the current video to a playlist.",
            "applicable_page": "VideoPage",
            "parameters": [
            {"name": "playlist", "type": "string", "description": "The ID or name of the playlist."}
            ],
            "example_adb_cmd": "adb shell am broadcast -a ADD_TO_PLAYLIST --es playlist \"1\""
        },
        {
            "name": "CREATE_PLAYLIST",
            "description": "Create a new playlist, and add the current vedio to a playlist.",
            "applicable_page": "VideoPage",
            "parameters": [
            {"name": "playlist", "type": "string", "description": "The name or ID of the playlist to create."}
            ],
            "example_adb_cmd": "adb shell am broadcast -a CREATE_PLAYLIST --es playlist \"1\""
        },
        {
            "name": "GET_PLAYLIST",
            "description": "Retrieve all playlists.",
            "applicable_page": "MainPage - Playlist tab",
            "parameters": [],
            "example_adb_cmd": "adb shell am broadcast -a GET_PLAYLIST"
        },
        {
            "name": "CLICK_PLAYLIST",
            "description": "Click a specific playlist by index.",
            "applicable_page": "MainPage - Playlist tab",
            "parameters": [
            {"name": "index", "type": "string", "description": "The index of the playlist to click."}
            ],
            "example_adb_cmd": "adb shell am broadcast -a CLICK_PLAYLIST --es index \"0\""
        },
        {
            "name": "GET_VIDEO_IN_PLAYLIST",
            "description": "Get videos inside the current playlist.",
            "applicable_page": "PlaylistPage",
            "parameters": [],
            "example_adb_cmd": "adb shell am broadcast -a GET_VIDEO_IN_PLAYLIST"
        },
        {
            "name": "CLICK_VIDEO_IN_PLAYLIST",
            "description": "Click a specific video inside the current playlist.",
            "applicable_page": "PlaylistPage",
            "parameters": [
            {"name": "index", "type": "string", "description": "The index of the video to click."}
            ],
            "example_adb_cmd": "adb shell am broadcast -a CLICK_VIDEO_IN_PLAYLIST --es index \"0\""
        },
        {
            "name": "SUBSCRIBE",
            "description": "Subscribe to the current channel.",
            "applicable_page": "ChannelPage",
            "parameters": [],
            "example_adb_cmd": "adb shell am broadcast -a SUBSCRIBE"
        },
        {
            "name": "CHANGE_TAB_IN_CHANNEL",
            "description": "Switch the tab within a channel page.",
            "applicable_page": "ChannelPage",
            "parameters": [
            {"name": "TAB_INDEX", "type": "int", "description": "The index of the tab to switch to in the channel page, 0 - Videos, 1 - Shorts, 2 - Live, 3 - Playlists, 4 - Community, 5 - About."}
            ],
            "example_adb_cmd": "adb shell am broadcast -a CHANGE_TAB_IN_CHANNEL --ei TAB_INDEX \"0\""
        },
        {
            "name": "GET_VIDEO_IN_CHANNEL",
            "description": "Retrieve the list of videos in the current channel.",
            "applicable_page": "ChannelPage - Video tab",
            "parameters": [],
            "example_adb_cmd": "adb shell am broadcast -a GET_VIDEO_IN_CHANNEL"
        },
        {
            "name": "CLICK_VIDEO_IN_CHANNEL",
            "description": "Click a specific video in the current channel.",
            "applicable_page": "ChannelPage - Video tab",
            "parameters": [
            {"name": "index", "type": "string", "description": "The index of the video to click."}
            ],
            "example_adb_cmd": "adb shell am broadcast -a CLICK_VIDEO_IN_CHANNEL --es index \"0\""
        }
    ]
    }

    # Load the app
    multi_app_manager.load_app_from_json(newpipe_app_data)

    # Print optimization info
    multi_app_manager.print_all_optimization_info()

    # Visualize graphs
    multi_app_manager.visualize_all_graphs()

    # Initialize ADB executor
    #executor = ADBIntentExecutor(multi_app_manager)

    # Example: Find and execute a path
    #print("\n=== Path Execution Example ===")
    #executor.execute_path("com.example.restaurantreviewapp", "Mainpage", "RestaurantPage")


if __name__ == "__main__":
    main()