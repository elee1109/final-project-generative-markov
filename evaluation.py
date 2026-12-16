from collections import deque
from dataclasses import dataclass
import math
from typing import AbstractSet, Iterable, Optional, TYPE_CHECKING

from preprocessing import calculate_ngram_frequencies, tokenize

if TYPE_CHECKING:
    import networkx as nx
    from matplotlib.axes import Axes
    from markov_text_generator import MarkovTextGenerator

#assisted with gpt 6.1 astra
def build_local_transition_graph(
    model: "MarkovTextGenerator", keyword: str, *, max_contexts: int = 1,
    max_successors: int = 6, depth: int = 2, max_nodes: int = 24,
) -> "nx.DiGraph":
    for name, value in (("max_contexts", max_contexts), ("max_successors", max_successors),
                        ("depth", depth), ("max_nodes", max_nodes)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if max_contexts > max_nodes:
        raise ValueError("max_nodes must be at least max_contexts")
    if model.mode != "word":
        raise ValueError("Keyword graphs require a word-level model")
    if not model.next_word_counts:
        raise ValueError("Fit the model before building a transition graph")
    keyword_tokens = tokenize(keyword)
    if len(keyword_tokens) != 1 or not any(c.isalnum() for c in keyword_tokens[0]):
        raise ValueError("keyword must be a single word token")
    normalized = keyword_tokens[0].casefold()
    candidates = [
        context for context in model.next_word_counts
        if any(token.replace("’", "'").casefold() == normalized for token in context)
    ]
    candidates.sort(key=lambda context: (
        -sum(model.next_word_counts[context].values()), context,
    ))
    if not candidates:
        raise ValueError(f"No learned context contains keyword {keyword!r}")

    import networkx as nx

    seeds = candidates[:max_contexts]
    graph = nx.DiGraph(keyword=keyword, order=model.k, temperature=1.0,
                       seed_contexts=tuple(seeds), depth=depth,
                       max_successors=max_successors, max_nodes=max_nodes)

    def add_context(context, distance):
        graph.add_node(
            context, distance=distance, is_seed=context in seeds,
            terminal=context[-1] == "<END>", expanded=False,
            transition_count=sum(model.next_word_counts.get(context, {}).values()),
        )

    def stopping_state(context):
        counts = model.next_word_counts.get(context, {})
        if context[-1] != "<END>" and counts.get("<END>", 0):
            return context[1:] + ("<END>",)
        return None

    def add_stopping_edge(context, distance):
        terminal = stopping_state(context)
        if terminal is None:
            return
        if terminal not in graph:
            add_context(terminal, distance + 1)
        counts = model.next_word_counts[context]
        probability = counts["<END>"] / sum(counts.values())
        graph.add_edge(context, terminal, count=counts["<END>"], token="<END>",
                       probability=probability, weight=probability)

    required_seeds = set(seeds)
    for context in seeds:
        terminal = stopping_state(context)
        if terminal is not None:
            required_seeds.add(terminal)
    if len(required_seeds) > max_nodes:
        raise ValueError("max_nodes is too small for the selected contexts and their <END> states")
    for context in seeds:
        add_context(context, 0)
    for context in seeds:
        add_stopping_edge(context, 0)
    queue = deque((context, 0) for context in seeds)
    visited = set()
    while queue:
        context, distance = queue.popleft()
        if context in visited:
            continue
        visited.add(context)
        counts = model.next_word_counts.get(context)
        if distance >= depth or not counts or graph.nodes[context]["terminal"]:
            continue
        graph.nodes[context]["expanded"] = True
        total = sum(counts.values())
        outcomes = sorted(
            ((token, count) for token, count in counts.items() if token != "<END>"),
            key=lambda item: (-item[1], item[0]),
        )
        for token, count in outcomes[:max_successors]:
            successor = context[1:] + (token,)
            if successor not in graph:
                required = {successor}
                terminal = stopping_state(successor)
                if terminal is not None:
                    required.add(terminal)
                if len(graph) + len(required.difference(graph)) > max_nodes:
                    continue
                add_context(successor, distance + 1)
                add_stopping_edge(successor, distance + 1)
            graph.add_edge(context, successor, count=count, token=token,
                           probability=count / total, weight=count / total)
            queue.append((successor, distance + 1))

    for context, attributes in graph.nodes(data=True):
        visible = math.fsum(edge["probability"] for edge in graph[context].values())
        attributes["omitted_probability"] = (
            max(0.0, 1.0 - visible) if attributes["transition_count"] else 0.0
        )
    return graph

#assisted with gpt 6.1 astra
def plot_local_transition_graph(
    graph: "nx.DiGraph", *, ax: Optional["Axes"] = None,
    title: Optional[str] = None, seed: int = 42, compact: bool = False,
    node_font_size: Optional[float] = None, node_gap: float = 36.0,
    show_edge_labels: bool = True,
) -> "Axes":

    import matplotlib.pyplot as plt
    from textwrap import wrap
    from matplotlib.font_manager import FontProperties
    from matplotlib.path import Path
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
    from matplotlib.textpath import TextPath
    import networkx as nx

    if not graph:
        raise ValueError("Cannot plot an empty transition graph")
    seeds = [node for node in graph if graph.nodes[node]["is_seed"]]
    terminals = [node for node in graph if graph.nodes[node]["terminal"]]
    others = [node for node in graph if node not in seeds and node not in terminals]
    node_font_size = (7 if compact else 10) if node_font_size is None else node_font_size
    if not math.isfinite(node_font_size) or node_font_size <= 0:
        raise ValueError("node_font_size must be positive and finite")
    if not math.isfinite(node_gap) or node_gap < 0:
        raise ValueError("node_gap must be nonnegative and finite")
    edge_font_size = 6 if compact else 9
    width_scale = 8.0 if compact else 20.0
    labels = {
        node: "\n".join(wrap(" ".join(node), width=10, break_long_words=False,
                            break_on_hyphens=False))
        for node in graph
    }
    font = FontProperties(family="DejaVu Sans")
    dimensions = {}
    padding = 6 if compact else 8
    for node, label in labels.items():
        line_width = max(
            TextPath((0, 0), line, size=node_font_size, prop=font).get_extents().width
            for line in label.splitlines()
        )
        text_height = len(label.splitlines()) * node_font_size * 1.2
        dimensions[node] = (max(24, line_width + 2 * padding), text_height + 2 * padding)
    node_diameter = max(math.hypot(*size) for size in dimensions.values())
    if ax is None:
        scale = max(1.0, node_diameter / 90, math.sqrt(len(graph) / 60))
        _, ax = plt.subplots(figsize=(20 * scale, 15 * scale), constrained_layout=True)

    frame_width = ax.figure.get_figwidth() * 72 - 90
    frame_height = ax.figure.get_figheight() * 72 - 150
    margin = node_diameter / 2 + 20
    raw = nx.spring_layout(graph.to_undirected(), seed=seed, weight=None,
                           k=2.2 / math.sqrt(len(graph)), iterations=1000)
    nodes_in_order = list(graph)
    coordinates = []
    for dimension, extent in ((0, frame_width), (1, frame_height)):
        low = min(point[dimension] for point in raw.values())
        high = max(point[dimension] for point in raw.values())
        coordinates.append([
            margin + (raw[node][dimension] - low) / (high - low) * (extent - 2 * margin)
            if high > low else extent / 2 for node in nodes_in_order
        ])
    points = [list(point) for point in zip(*coordinates)]
    for _ in range(1000):
        largest_overlap = 0.0
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                dx = points[j][0] - points[i][0]
                dy = points[j][1] - points[i][1]
                width_i, height_i = dimensions[nodes_in_order[i]]
                width_j, height_j = dimensions[nodes_in_order[j]]
                overlaps = ((width_i + width_j) / 2 + node_gap - abs(dx),
                            (height_i + height_j) / 2 + node_gap - abs(dy))
                if min(overlaps) <= 0:
                    continue
                dimension = 0 if overlaps[0] < overlaps[1] else 1
                overlap = overlaps[dimension]
                largest_overlap = max(largest_overlap, overlap)
                shift = overlap / 2 + 0.01
                direction = 1 if points[j][dimension] >= points[i][dimension] else -1
                movement = shift * direction
                extent = frame_width if dimension == 0 else frame_height
                points[i][dimension] = min(extent - margin, max(margin, points[i][dimension] - movement))
                points[j][dimension] = min(extent - margin, max(margin, points[j][dimension] + movement))
        if largest_overlap < 0.05:
            break
    positions = dict(zip(nodes_in_order, points))
    node_artists = {}
    for node, (x, y) in positions.items():
        width, height = dimensions[node]
        left, bottom = x - width / 2, y - height / 2
        fill = "#3569A4" if node in seeds else "#E5E7EB" if node in terminals else "#F1F5FA"
        if node in terminals:
            cut = min(width, height) * 0.15
            patch = Polygon([
                (left + cut, bottom), (left + width - cut, bottom),
                (left + width, bottom + cut), (left + width, bottom + height - cut),
                (left + width - cut, bottom + height), (left + cut, bottom + height),
                (left, bottom + height - cut), (left, bottom + cut),
            ], closed=True, facecolor=fill, edgecolor="#3569A4", linewidth=1, zorder=2)
        else:
            patch = FancyBboxPatch((left, bottom), width, height,
                                  boxstyle="round,pad=0,rounding_size=4", facecolor=fill,
                                  edgecolor="#3569A4", linewidth=1, zorder=2)
        patch.set_gid("transition-node")
        ax.add_patch(patch)
        node_artists[node] = patch
    for nodes in (seeds, others, terminals):
        nx.draw_networkx_labels(
            graph, positions, labels={node: labels[node] for node in nodes},
            font_color="white" if nodes is seeds else "#292929", font_size=node_font_size,
            font_family="DejaVu Sans", ax=ax,
        )
    edges = [(u, v) for u, v in graph.edges if u != v]
    loops = [(u, v) for u, v in graph.edges if u == v]
    edge_widths = [width_scale * graph[u][v]["probability"] for u, v in edges]
    for (source, target), width in zip(edges, edge_widths):
        artist = FancyArrowPatch(
            positions[source], positions[target], patchA=node_artists[source],
            patchB=node_artists[target], shrinkA=2, shrinkB=2,
            arrowstyle="-|>", mutation_scale=max(14 if compact else 20, 3.5 * width),
            linewidth=width, color="#626262", zorder=1,
        )
        artist.set_gid("transition-edge")
        artist.set_joinstyle("miter")
        ax.add_patch(artist)
    if loops:
        for context, _ in loops:
            x, y = positions[context]
            width, height = dimensions[context]
            radius = max(width, height) / 2
            endpoint_x = width / 2 + 2
            path = Path(
                [(x + endpoint_x, y + height / 4), (x + 2.4 * radius, y + 1.8 * radius),
                 (x + 2.4 * radius, y - 1.8 * radius), (x + endpoint_x, y - height / 4)],
                [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4],
            )
            artist = FancyArrowPatch(path=path, arrowstyle="-|>", color="#626262", zorder=1,
                                     mutation_scale=max(14 if compact else 20,
                                                        3.5 * width_scale * graph[context][context]["probability"]),
                                     linewidth=width_scale * graph[context][context]["probability"])
            artist.set_gid("transition-edge")
            artist.set_joinstyle("miter")
            ax.add_patch(artist)
    if show_edge_labels:
        label_boxes = []
        node_boxes = [(x - dimensions[node][0] / 2 - 5, y - dimensions[node][1] / 2 - 5,
                       x + dimensions[node][0] / 2 + 5, y + dimensions[node][1] / 2 + 5)
                      for node, (x, y) in positions.items()]

        def overlap_area(first, second):
            return (max(0, min(first[2], second[2]) - max(first[0], second[0]))
                    * max(0, min(first[3], second[3]) - max(first[1], second[1])))

        for source, target in edges:
            edge = graph[source][target]
            label = f"{edge['probability']:.1%}\n(n={edge['count']:,})"
            half_width = (max(TextPath((0, 0), line, size=edge_font_size).get_extents().width
                              for line in label.splitlines()) + 10) / 2
            half_height = edge_font_size * 1.2 + 5
            x1, y1 = positions[source]
            x2, y2 = positions[target]
            dx, dy = x2 - x1, y2 - y1
            length = math.hypot(dx, dy) or 1
            candidates = []
            for fraction in (0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8):
                for offset in (0, 18, -18, 36, -36, 54, -54):
                    x = x1 + fraction * dx - offset * dy / length
                    y = y1 + fraction * dy + offset * dx / length
                    box = (x - half_width, y - half_height, x + half_width, y + half_height)
                    penalty = sum(overlap_area(box, other) for other in node_boxes + label_boxes)
                    outside = max(0, -box[0]) + max(0, -box[1]) + max(0, box[2] - frame_width) + max(0, box[3] - frame_height)
                    anchor = (x1 + fraction * dx, y1 + fraction * dy)
                    candidates.append(((penalty + 1000 * outside, abs(offset), abs(fraction - 0.5)),
                                       x, y, box, anchor, offset))
            _, x, y, box, anchor, offset = min(candidates, key=lambda candidate: candidate[0])
            label_boxes.append(box)
            if offset:
                ax.plot([anchor[0], x], [anchor[1], y], color="#888888",
                        linewidth=0.6, linestyle=":", zorder=1)
            text = ax.text(x, y, label, ha="center", va="center", fontsize=edge_font_size,
                           bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.95},
                           zorder=4)
            text.set_gid("transition-probability")
        for context, _ in loops:
            edge = graph[context][context]
            x, y = positions[context]
            ax.annotate(
                f"{edge['probability']:.1%}\n(n={edge['count']:,})",
                (x + 0.8 * max(dimensions[context]), y + 0.6 * max(dimensions[context])),
                ha="center", va="bottom", fontsize=edge_font_size,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.95},
            )
    occurrences = sum(graph.nodes[node]["transition_count"] for node in seeds)
    subtitle = (f"{occurrences:,} seed-context transitions" if compact else
                f"k={graph.graph['order']}; T=1; {occurrences:,} seed-context transitions")
    ax.set_title((title or f"Local transitions around {graph.graph['keyword']!r}")
                 + "\n" + subtitle, loc="left", fontsize=9 if compact else 12,
                 pad=12 if compact else 18)
    ax.set_xlim(0, frame_width)
    ax.set_ylim(0, frame_height)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    return ax


def mean_next_word_entropy(
    model: "MarkovTextGenerator", temperature: float = 1.0,
) -> float:
    """Return training-frequency-weighted predictive entropy in bits per token.

    Apply the generator's temperature rule to each context's next-token counts.
    Weight context entropies by their original transition counts, keeping the
    context distribution fixed across temperatures. Include every learned
    outcome (punctuation and <END> when present); this is not generated-text
    entropy, held-out cross-entropy, or a measure of coherence.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    total_transitions = sum(
        sum(counts.values()) for counts in model.next_word_counts.values()
    )
    if total_transitions == 0:
        raise ValueError("Fit the model on nonempty training data before measuring entropy")

    def weighted_entropy(counts):
        if len(counts) == 1:
            return 0.0
        largest = max(counts.values())
        weights = [(count / largest) ** (1.0 / temperature) for count in counts.values()]
        normalizer = math.fsum(weights)
        probabilities = [weight / normalizer for weight in weights]
        entropy = -math.fsum(p * math.log2(p) for p in probabilities if p > 0)
        return sum(counts.values()) * entropy

    return math.fsum(
        weighted_entropy(counts) for counts in model.next_word_counts.values()
    ) / total_transitions


@dataclass(frozen=True)
class OverlapScore:
    matching_windows: int
    total_windows: int

    @property
    def percentage(self) -> Optional[float]:
        """Return N/A as None when no five-word windows are available."""
        if self.total_windows == 0:
            return None
        return 100.0 * self.matching_windows / self.total_windows


def build_five_word_reference(
    training_posts: Iterable[Iterable[str]],
) -> set[tuple[str, ...]]:
    """Collect normalized five-word phrases within separate training posts.

    Supply word-tokenized, unpadded posts. Words are lowercased; punctuation,
    numbers, and boundary markers are ignored. Windows may span sentences
    within one post, but never cross between posts.
    """
    counts = calculate_ngram_frequencies(training_posts, min_n=5, max_n=5)[5]
    return set(counts)


def five_word_overlap(
    generated_posts: Iterable[str],
    training_phrases: AbstractSet[tuple[str, ...]],
) -> OverlapScore:
    """Score normalized five-word occurrences against the training reference.

    Tokenize each generated post as words, even for character-generated text.
    Repeated phrases count once per occurrence. Pool window counts across
    samples, keeping their boundaries intact, rather than averaging percentages.
    """
    if isinstance(generated_posts, str):
        raise TypeError("Pass a collection of generated posts, not one string")
    counts = calculate_ngram_frequencies(
        (tokenize(post) for post in generated_posts), min_n=5, max_n=5
    )[5]
    matching = sum(count for phrase, count in counts.items() if phrase in training_phrases)
    return OverlapScore(matching, sum(counts.values()))
