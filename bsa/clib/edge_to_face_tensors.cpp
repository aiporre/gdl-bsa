#include <torch/extension.h>
#include <ATen/ATen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <algorithm>

namespace py = pybind11;

// cpp has no tuple lets' crate one :)
//
struct TupleHash {
        std::size_t operator()(const std::tuple<int64_t, int64_t, int64_t>& t) const {

        std::size_t h1 = std::hash<int64_t>()(std::get<0>(t));
        std::size_t h2 = std::hash<int64_t>()(std::get<1>(t));
        std::size_t h3 = std::hash<int64_t>()(std::get<2>(t));
	// combine the hashes
        return h1 ^ (h2 << 1) ^ (h3 << 2);
    }
};

// Utility to create a unique key for a triangle
inline std::tuple<int64_t, int64_t, int64_t> canonical_face(int64_t u, int64_t v, int64_t w) {
    std::vector<int64_t> nodes = {u, v, w};
    std::sort(nodes.begin(), nodes.end());
    return std::make_tuple(nodes[0], nodes[1], nodes[2]);
}

// Main function: Accepts edge_index (2, E) and num_nodes, returns (3, F) face tensor
torch::Tensor edge_to_face_tensors(torch::Tensor edge_index, int64_t num_nodes) {
    // Ensure input is on CPU
    if (!edge_index.device().is_cpu()) {
        edge_index = edge_index.cpu();
    }
    TORCH_CHECK(edge_index.dim() == 2 && edge_index.size(0) == 2, "edge_index must be of shape (2, E)");

    // Build adjacency list
    std::vector<std::unordered_set<int64_t> > adj(num_nodes);
    auto edge_acc = edge_index.accessor<int64_t, 2>();
    for (int64_t i = 0; i < edge_index.size(1); ++i) {
        int64_t u = edge_acc[0][i];
        int64_t v = edge_acc[1][i];
        adj[u].insert(v);
        adj[v].insert(u);
    }

    //std::unordered_set<std::tuple<int64_t, int64_t, int64_t> > faces_set;
    std::unordered_set<std::tuple<int64_t, int64_t, int64_t>, TupleHash> faces_set;
    std::vector<std::array<int64_t, 3> > faces;
    for (int64_t u = 0; u < num_nodes; ++u) {
        const auto &neighbors = adj[u];
        std::vector<int64_t> neigh_vec(neighbors.begin(), neighbors.end());
        for (size_t i = 0; i < neigh_vec.size(); ++i) {
            int64_t v = neigh_vec[i];
            for (size_t j = i + 1; j < neigh_vec.size(); ++j) {
                int64_t w = neigh_vec[j];
                if (adj[v].count(w)) {
                    auto face = canonical_face(u, v, w);
                    if (faces_set.count(face) == 0) {
                        faces_set.insert(face);
                        faces.push_back({std::get < 0 > (face), std::get < 1 > (face), std::get < 2 > (face)});
                    }
                }
            }
        }
    }
    // Convert to tensor (3, F)
    if (faces.empty()) {
        return torch::empty({3, 0}, torch::dtype(torch::kLong));
    }
    auto options = torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU);
    torch::Tensor face_tensor = torch::empty({static_cast<int64_t>(faces.size()), 3}, options);
    auto face_acc = face_tensor.accessor<int64_t, 2>();
    for (size_t i = 0; i < faces.size(); ++i) {
        face_acc[i][0] = faces[i][0];
        face_acc[i][1] = faces[i][1];
        face_acc[i][2] = faces[i][2];
    }
    // Return as (3, F)
    return face_tensor.t().contiguous();
}

PYBIND11_MODULE(edge_to_face_tensors, m) {
    m.def("edge_to_face_tensors", &edge_to_face_tensors, "Convert edge_index to face tensor (triangles)",
          py::arg("edge_index"), py::arg("num_nodes"));
}
