import os
import re
import networkx as nx
from itertools import combinations
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
import logging

# Pattern to extract tablet ID from first line: &P123456 = ...
TABLET_PATTERN = re.compile(r'&([A-Za-z0-9_]+)\s*=')
# Pattern to match sign tokens starting with M### or X, with optional +/~ segments
SIGN_PATTERN = re.compile(r'\b(?:M\d{3}|X)(?:[~+][A-Za-z0-9]+)*\b')

def normalize_sign(sign):
    return sign.upper()

logger = logging.getLogger(__name__)

def setup_logging(log_file):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler()
        ],
    )

def load_signs_list(signs_file):
    """Load the list of signs from signs.txt"""
    with open(signs_file, 'r', encoding='utf-8') as f:
        signs = set()
        for line in f:
            line = line.strip()
            if line:
                signs.add(normalize_sign(line))
    return signs

def parse_atf_file(filepath):
    """Returns (tablet_id, list_of_M_symbols) or (None, []) on failure."""
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    if not lines:
        return None, []

    # Extract tablet ID from first line
    first_line = lines[0]
    tablet_match = TABLET_PATTERN.search(first_line)
    if not tablet_match:
        return None, []
    tablet_id = tablet_match.group(1)

    # Now parse symbols from obverse section
    symbols = []
    in_obverse = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped == '@obverse':
            in_obverse = True
            continue
        if stripped == '@reverse' or (stripped.startswith('@') and in_obverse):
            in_obverse = False
            continue
        if in_obverse and not stripped.startswith('#'):
            # Extract all M### patterns
            found = SIGN_PATTERN.findall(stripped)
            symbols.extend(normalize_sign(symbol) for symbol in found)

    # Deduplicate symbols per tablet
    symbols = list(set(symbols))
    return tablet_id, symbols

def build_sign_weighted_graph(atf_dir, signs_list):
    """
    Builds a weighted graph where:
    - Nodes are signs (from signs_list)
    - Edges represent co-occurrence of signs in the same tablets
    - Edge weight = number of tablets where both signs appear together
    - Each sign node has metadata: degree, total mentions, and list of tablets
    """
    # Dictionary to store sign -> list of tablets mapping
    sign_tablets = defaultdict(set)
    
    # Dictionary to store sign -> mention count (total occurrences across all tablets)
    sign_mentions = defaultdict(int)
    
    # Process all ATF files
    file_count = 0
    filtered_count = 0
    
    for filename in os.listdir(atf_dir):
        if not filename.endswith('.atf'):
            continue
        filepath = os.path.join(atf_dir, filename)
        tablet_id, symbols = parse_atf_file(filepath)
        
        if tablet_id is None:
            logger.warning("Warning: Could not parse tablet ID in %s", filename)
            continue
        
        # Filter: only process tablets that have at least one sign from signs_list
        symbols_set = set(symbols)
        matching_signs = symbols_set & signs_list
        
        if matching_signs:
            file_count += 1
            # Record which tablets each sign appears in
            for sign in matching_signs:
                sign_tablets[sign].add(tablet_id)
                # Count mentions (each occurrence in the tablet)
                sign_mentions[sign] += symbols.count(sign)
        else:
            filtered_count += 1
        
        if file_count % 100 == 0:
            logger.info("Processed %s matching tablets...", file_count)
    
    logger.info("✅ Processed %s tablets with matching signs", file_count)
    logger.info("   Filtered out %s tablets without matching signs", filtered_count)
    logger.info("   Found %s signs from the input list", len(sign_tablets))
    
    # Create a new graph where nodes are signs
    G = nx.Graph()
    
    # Add all sign nodes with metadata
    for sign in signs_list:
        tablets_list = sorted(list(sign_tablets.get(sign, set())))
        tablets_str = ','.join(tablets_list)
        mention_count = sign_mentions.get(sign, 0)
        
        G.add_node(
            sign,
            type="sign",
            label=sign,
            tablets=tablets_str,  # List of tablets as comma-separated string
            tablet_count=len(tablets_list),  # Number of tablets this sign appears in
            mention_count=mention_count  # Total number of mentions
        )
    
    # Calculate weights between all pairs of signs
    # Weight = number of tablets where both signs co-occur
    processed_pairs = 0
    for sign1, sign2 in combinations(signs_list, 2):
        if sign1 != sign2:
            # Find intersection of tablets where both signs appear
            common_tablets = sign_tablets[sign1] & sign_tablets[sign2]
            weight = len(common_tablets)
            
            # Only add edge if signs co-occur in at least one tablet
            if weight > 0:
                G.add_edge(sign1, sign2, weight=weight, common_tablets_count=weight)
        
        processed_pairs += 1
        if processed_pairs % 10000 == 0:
            logger.info("Processed %s sign pairs...", processed_pairs)
    
    # Check for self-loops
    self_loops = list(nx.selfloop_edges(G))
    if self_loops:
        logger.warning("⚠️  Warning: Found %s self-loops. Removing them.", len(self_loops))
        G.remove_edges_from(self_loops)
    else:
        logger.info("✅ No self-loops detected in the graph.")
    
    logger.info("✅ Done. Nodes: %s, Edges: %s", G.number_of_nodes(), G.number_of_edges())
    return G, sign_tablets, sign_mentions

def calculate_closeness_centrality(graph):
    """
    Calculate closeness centrality for each sign in the graph.
    """
    logger.info("📊 Calculating closeness centrality...")
    
    # Calculate closeness centrality
    closeness_centrality = nx.closeness_centrality(graph, distance='weight')
    
    # Sort signs by closeness centrality in descending order
    sorted_signs = sorted(closeness_centrality.items(), key=lambda x: x[1], reverse=True)
    
    logger.info("🏆 Top 10 signs by closeness centrality:")
    for i, (sign, closeness) in enumerate(sorted_signs[:10]):
        logger.info("%2d. %-10s - Closeness: %.6f", i + 1, sign, closeness)
    
    return closeness_centrality, sorted_signs

def calculate_other_centralities(graph):
    """
    Calculate other centrality measures for comparison.
    """
    logger.info("📊 Calculating other centrality measures...")
    
    # Degree centrality
    degree_centrality = nx.degree_centrality(graph)
    
    # Betweenness centrality
    betweenness_centrality = nx.betweenness_centrality(graph, weight='weight')
    
    # Eigenvector centrality
    try:
        eigenvector_centrality = nx.eigenvector_centrality(graph, weight='weight', max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        logger.warning("⚠️ Eigenvector centrality failed to converge. Falling back to per-component computation.")
        eigenvector_centrality = {}
        for component in nx.connected_components(graph):
            subgraph = graph.subgraph(component)
            sub_centrality = nx.eigenvector_centrality(subgraph, weight='weight', max_iter=1000)
            eigenvector_centrality.update(sub_centrality)
        
    # Sort by each measure
    sorted_degree = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)
    sorted_betweenness = sorted(betweenness_centrality.items(), key=lambda x: x[1], reverse=True)
    sorted_eigenvector = sorted(eigenvector_centrality.items(), key=lambda x: x[1], reverse=True)
    
    logger.info("🏆 Top 10 signs by degree centrality:")
    for i, (sign, centrality) in enumerate(sorted_degree[:10]):
        logger.info("%2d. %-10s - Degree: %.6f", i + 1, sign, centrality)
    
    logger.info("🏆 Top 10 signs by betweenness centrality:")
    for i, (sign, centrality) in enumerate(sorted_betweenness[:10]):
        logger.info("%2d. %-10s - Betweenness: %.6f", i + 1, sign, centrality)
    
    logger.info("🏆 Top 10 signs by eigenvector centrality:")
    for i, (sign, centrality) in enumerate(sorted_eigenvector[:10]):
        logger.info("%2d. %-10s - Eigenvector: %.6f", i + 1, sign, centrality)
    
    return {
        'degree': degree_centrality,
        'betweenness': betweenness_centrality,
        'eigenvector': eigenvector_centrality
    }

def visualize_centrality_distribution(closeness_centrality, other_centralities):
    """
    Create visualizations of centrality distributions.
    """
    logger.info("📈 Creating visualizations...")
    
    # Prepare data
    closeness_values = list(closeness_centrality.values())
    degree_values = list(other_centralities['degree'].values())
    betweenness_values = list(other_centralities['betweenness'].values())
    eigenvector_values = list(other_centralities['eigenvector'].values())
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Distribution of Centrality Measures for Signs', fontsize=16)
    
    # Plot closeness centrality distribution
    axes[0, 0].hist(closeness_values, bins=30, edgecolor='black', alpha=0.7)
    axes[0, 0].set_title('Closeness Centrality Distribution')
    axes[0, 0].set_xlabel('Closeness Centrality')
    axes[0, 0].set_ylabel('Frequency')
    
    # Plot degree centrality distribution
    axes[0, 1].hist(degree_values, bins=30, edgecolor='black', alpha=0.7, color='orange')
    axes[0, 1].set_title('Degree Centrality Distribution')
    axes[0, 1].set_xlabel('Degree Centrality')
    axes[0, 1].set_ylabel('Frequency')
    
    # Plot betweenness centrality distribution
    axes[1, 0].hist(betweenness_values, bins=30, edgecolor='black', alpha=0.7, color='green')
    axes[1, 0].set_title('Betweenness Centrality Distribution')
    axes[1, 0].set_xlabel('Betweenness Centrality')
    axes[1, 0].set_ylabel('Frequency')
    
    # Plot eigenvector centrality distribution
    axes[1, 1].hist(eigenvector_values, bins=30, edgecolor='black', alpha=0.7, color='red')
    axes[1, 1].set_title('Eigenvector Centrality Distribution')
    axes[1, 1].set_xlabel('Eigenvector Centrality')
    axes[1, 1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('sign_centrality_distributions.png', dpi=300, bbox_inches='tight')
    logger.info("📁 Centrality distribution plot saved as 'sign_centrality_distributions.png'")
    plt.show()


def visualize_network_centrality(graph, closeness_centrality, other_centralities, top_n=50):
    """
    Create a network visualization showing centrality measures.
    """
    logger.info("🌐 Creating network visualization with top %s most central signs...", top_n)
    
    # Get top N signs by closeness centrality
    top_signs = set()
    sorted_closeness = sorted(closeness_centrality.items(), key=lambda x: x[1], reverse=True)
    top_signs.update([sign for sign, _ in sorted_closeness[:top_n]])
    
    # Also include top N by other measures
    for measure_name, centrality_dict in other_centralities.items():
        sorted_measure = sorted(centrality_dict.items(), key=lambda x: x[1], reverse=True)
        top_signs.update([sign for sign, _ in sorted_measure[:top_n//2]])
    
    # Create subgraph
    subgraph = graph.subgraph(top_signs).copy()
    
    if subgraph.number_of_nodes() == 0:
        logger.warning("⚠️  No nodes to visualize.")
        return
    
    # Calculate node sizes based on closeness centrality
    node_sizes = [max(20, closeness_centrality[node] * 5000) for node in subgraph.nodes()]
    
    # Calculate colors based on degree centrality
    degree_vals = [other_centralities['degree'][node] for node in subgraph.nodes()]
    norm_degrees = [(val - min(degree_vals)) / (max(degree_vals) - min(degree_vals) + 0.0001) for val in degree_vals]
    
    # Create layout
    plt.figure(figsize=(16, 12))
    pos = nx.spring_layout(subgraph, k=1, iterations=50)
    
    # Draw the network
    nx.draw_networkx_nodes(subgraph, pos,
                          node_size=node_sizes,
                          node_color=norm_degrees,
                          cmap=plt.cm.viridis,
                          alpha=0.7)
    
    # Draw edges with width proportional to weight
    edge_widths = [subgraph[u][v]['weight'] / max([subgraph[u][v]['weight'] for u, v in subgraph.edges()], default=1) * 3
                   for u, v in subgraph.edges()]
    nx.draw_networkx_edges(subgraph, pos, width=edge_widths, alpha=0.4, edge_color='gray')
    
    # Add labels for the most central nodes
    most_central = dict(sorted_closeness[:15])
    labels = {node: node if node in most_central else '' for node in subgraph.nodes()}
    nx.draw_networkx_labels(subgraph, pos, labels, font_size=8)
    
    plt.title(f'Top {len(top_signs)} Signs Network Visualization\n(Node size = Closeness Centrality, Color = Degree Centrality)')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('sign_network_centrality.png', dpi=300, bbox_inches='tight')
    logger.info("📁 Network visualization saved as 'sign_network_centrality.png'")
    plt.show()

def save_centrality_results(closeness_centrality, other_centralities, sign_tablets, filename="sign_centrality_analysis.csv"):
    """
    Save centrality results to a CSV file with tablet lists.
    """
    logger.info("💾 Saving centrality results to %s...", filename)
    
    import csv
    
    with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['sign', 'closeness_centrality', 'degree_centrality', 'betweenness_centrality', 
                      'eigenvector_centrality', 'tablet_count', 'tablets']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for sign in closeness_centrality.keys():
            tablets_list = sorted(list(sign_tablets.get(sign, set())))
            tablets_str = ','.join(tablets_list)
            writer.writerow({
                'sign': sign,
                'closeness_centrality': closeness_centrality.get(sign, 0),
                'degree_centrality': other_centralities['degree'].get(sign, 0),
                'betweenness_centrality': other_centralities['betweenness'].get(sign, 0),
                'eigenvector_centrality': other_centralities['eigenvector'].get(sign, 0),
                'tablet_count': len(tablets_list),
                'tablets': tablets_str
            })
    
    logger.info("✅ Centrality results saved to %s", filename)


def export_for_gephi(graph, closeness_centrality, other_centralities, filename="sign_network_for_gephi.gexf"):
    """
    Export the network with centrality measures as node attributes for Gephi.
    """
    logger.info("🌍 Exporting network for Gephi to %s...", filename)
    
    # Add centrality measures as node attributes
    for node in graph.nodes():
        graph.nodes[node]['closeness_centrality'] = closeness_centrality.get(node, 0)
        graph.nodes[node]['degree_centrality'] = other_centralities['degree'].get(node, 0)
        graph.nodes[node]['betweenness_centrality'] = other_centralities['betweenness'].get(node, 0)
        graph.nodes[node]['eigenvector_centrality'] = other_centralities['eigenvector'].get(node, 0)
    
    # Write the graph to GEXF format
    nx.write_gexf(graph, filename)
    logger.info("✅ Network exported for Gephi to %s", filename)
    logger.info("💡 Open in Gephi to visualize and analyze the network with centrality measures as node attributes.")

def main():
    setup_logging("sign_network_analysis.log")
    ATF_DIRECTORY = "./atf"  # 👈 Update this to your folder path
    SIGNS_FILE = "unique_signs.txt"  # Path to the signs list file
    
    # Load the signs list
    logger.info("📋 Loading signs from %s...", SIGNS_FILE)
    signs_list = load_signs_list(SIGNS_FILE)
    logger.info("✅ Loaded %s signs from %s", len(signs_list), SIGNS_FILE)
    
    # Build the weighted sign graph
    graph, sign_tablets, sign_mentions = build_sign_weighted_graph(ATF_DIRECTORY, signs_list)
    
    # Calculate closeness centrality
    closeness_centrality, sorted_signs = calculate_closeness_centrality(graph)
    
    # Calculate other centrality measures for comparison
    other_centralities = calculate_other_centralities(graph)
    
    # Visualize the distributions
    visualize_centrality_distribution(closeness_centrality, other_centralities)
    
    # Visualize the network with centrality measures
    visualize_network_centrality(graph, closeness_centrality, other_centralities)
    
    # Save results to CSV
    save_centrality_results(closeness_centrality, other_centralities, sign_tablets)
    
    # Export network for Gephi
    export_for_gephi(graph, closeness_centrality, other_centralities)
    
    # Print summary statistics
    logger.info("📋 Summary Statistics:")
    logger.info("   Number of signs: %s", graph.number_of_nodes())
    logger.info("   Number of connections: %s", graph.number_of_edges())
    logger.info("   Average closeness centrality: %.6f", np.mean(list(closeness_centrality.values())))
    logger.info("   Std deviation of closeness centrality: %.6f", np.std(list(closeness_centrality.values())))
    logger.info("   Max closeness centrality: %.6f", max(closeness_centrality.values()))
    logger.info("   Min closeness centrality: %.6f", min(closeness_centrality.values()))
    
    logger.info("🎉 Sign network analysis complete!")

if __name__ == "__main__":
    main()
