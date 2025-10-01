import igraph as ig
import navis
import networkx as nx
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import spatial
from sklearn.decomposition import PCA


def navis_to_networkx_graph(
    skel,
) -> nx.Graph:
    """Get a NetworkX graph from a navis Skeleton."""
    return skel.graph.to_undirected()


def to_networkx_graph(
    verts: npt.NDArray[np.float32],
    edges: npt.NDArray[np.int64],
) -> nx.Graph:
    """Convert numpy arrays of vertices and edges to a NetworkX graph."""
    g = nx.Graph(undirected=True)
    g.add_nodes_from(range(verts.shape[0]))
    g.add_edges_from(edges)
    return g


def get_orientations(
    skel,
    hops: int = 2,
) -> npt.NDArray[np.float32]:
    pca = PCA(n_components=1)
    oris = []
    g = skel.graph.to_undirected()
    for n in g.nodes:
        x = skel.vertices[np.array(list(nx.ego_graph(g, n, radius=hops).nodes)) - 1]
        pca.fit(x - x.mean(axis=0))
        oris.append(pca.components_[0])
    return np.array(oris)


def build_proximity_edgelist(
    all_vert_df: pd.DataFrame,
    spatial_cols: list[str],
    ori_cols: list[str],
    max_radius: float,
) -> pd.DataFrame:
    kdt = spatial.KDTree(all_vert_df[spatial_cols].values)
    neighbors = kdt.query_ball_tree(kdt, r=max_radius)

    es = [
        (min(ii, jj), max(ii, jj))
        for ii, nbrs in enumerate(neighbors)
        for jj in nbrs
        if ii != jj
    ]
    es = np.array(list(set(es)))

    X_i = all_vert_df.iloc[es[:, 0]][ori_cols].values
    X_j = all_vert_df.iloc[es[:, 1]][ori_cols].values
    dcos = 1 - np.abs(np.sum(X_i * X_j, axis=1))
    dist = np.linalg.norm(
        all_vert_df[spatial_cols].iloc[es[:, 0]].values
        - all_vert_df[spatial_cols].iloc[es[:, 1]].values,
        axis=1,
    )
    edgelist_df = pd.DataFrame(
        {
            "i": es[:, 0],
            "j": es[:, 1],
            "dcos": dcos,
            "dx": dist,
        }
    )
    edgelist_df = edgelist_df.merge(
        all_vert_df[["obj_id"]]
        .reset_index()
        .rename(columns={"index": "i", "obj_id": "obj_id_i"}),
        on="i",
    ).merge(
        all_vert_df[["obj_id"]]
        .reset_index()
        .rename(columns={"index": "j", "obj_id": "obj_id_j"}),
        on="j",
    )
    return edgelist_df


def make_specific_graph(
    n_verts: int,
    edgelist_df: pd.DataFrame,
    dcos_thresh: float,
    dist_thresh: float,
) -> ig.Graph:
    gdf = edgelist_df.query(
        "dcos <= @dcos_thresh and dx <= @dist_thresh and obj_id_i != obj_id_j"
    )
    g = ig.Graph(directed=False)
    g.add_vertices(n_verts)
    g.add_edges(gdf[["i", "j"]].values)
    return g
