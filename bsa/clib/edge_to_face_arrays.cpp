#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <array>
#include <unordered_set>
#include <unordered_map>
#include <algorithm>

namespace py = pybind11;

std::vector<std::array<int, 3>> edge_to_face_arrays(const std::vector<std::array<int, 2>>& edges, int num_nodes) {
    // Build adjacency list
    std::vector<std::unordered_set<int>> adj(num_nodes);
    for (const auto& e : edges) {
        adj[e[0]].insert(e[1]);
        adj[e[1]].insert(e[0]);
    }
    std::unordered_set<std::string> faces_set;
    std::vector<std::array<int, 3>> faces;
    for (int u = 0; u < num_nodes; ++u) {
        for (auto v_it = adj[u].begin(); v_it != adj[u].end(); ++v_it) {
            int v = *v_it;
            for (auto w_it = std::next(v_it); w_it != adj[u].end(); ++w_it) {
                int w = *w_it;
                if (adj[v].count(w)) {
                    // Sort for canonical form
                    std::array<int, 3> face = {u, v, w};
                    std::sort(face.begin(), face.end());
                    // Use string as a unique key
                    std::string key = std::to_string(face[0]) + "_" + std::to_string(face[1]) + "_" + std::to_string(face[2]);
                    if (faces_set.count(key) == 0) {
                        faces_set.insert(key);
                        faces.push_back(face);
                    }
                }
            }
        }
    }
    return faces;
}

PYBIND11_MODULE(edge_to_face_arrays, m) {
    m.def("edge_to_face_arrays", &edge_to_face_arrays, "Convert edge list to triangle faces accepts arrays",
          py::arg("edges"), py::arg("num_nodes"));
}
