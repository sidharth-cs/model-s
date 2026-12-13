#include "xatlas.h"
#include "CXatlas.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

// Split faces into 2^depth spatial chunks (median cuts on centroid, longest axis) so
// xatlas computes charts for each chunk on its own thread. Cut lines become UV seams.
static void kdSplit(const float* p, const uint32_t* ix, std::vector<uint32_t>& faces,
                    size_t lo, size_t hi, int depth, std::vector<std::pair<size_t,size_t>>& out) {
    if (depth == 0 || hi - lo < 2048) { out.push_back({lo, hi}); return; }
    float mn[3] = {1e30f,1e30f,1e30f}, mx[3] = {-1e30f,-1e30f,-1e30f};
    auto cen = [&](uint32_t f, int k) {
        return p[ix[f*3]*3+k] + p[ix[f*3+1]*3+k] + p[ix[f*3+2]*3+k];
    };
    for (size_t i = lo; i < hi; i++) for (int k = 0; k < 3; k++) {
        float c = cen(faces[i], k); mn[k] = std::min(mn[k], c); mx[k] = std::max(mx[k], c);
    }
    int ax = 0; for (int k = 1; k < 3; k++) if (mx[k]-mn[k] > mx[ax]-mn[ax]) ax = k;
    size_t mid = (lo + hi) / 2;
    std::nth_element(faces.begin()+lo, faces.begin()+mid, faces.begin()+hi,
                     [&](uint32_t a, uint32_t b) { return cen(a, ax) < cen(b, ax); });
    kdSplit(p, ix, faces, lo, mid, depth-1, out);
    kdSplit(p, ix, faces, mid, hi, depth-1, out);
}

extern "C" XatlasResult* xatlas_unwrap(const float* positions, uint32_t vertexCount,
                                       const uint32_t* indices, uint32_t faceCount) {
    const int depth = 3;   // 8 chunks: 250k faces 37 s -> 3.3 s on M5 (10 cores)
    std::vector<uint32_t> faces(faceCount);
    std::iota(faces.begin(), faces.end(), 0u);
    std::vector<std::pair<size_t,size_t>> chunks;
    kdSplit(positions, indices, faces, 0, faceCount, depth, chunks);

    xatlas::Atlas* atlas = xatlas::Create();
    std::vector<std::vector<uint32_t>> localToGlobal(chunks.size());
    std::vector<uint32_t> g2l(vertexCount, UINT32_MAX);
    for (size_t c = 0; c < chunks.size(); c++) {
        auto& l2g = localToGlobal[c];
        std::vector<float> pos; std::vector<uint32_t> idx;
        for (size_t i = chunks[c].first; i < chunks[c].second; i++) {
            uint32_t f = faces[i];
            for (int k = 0; k < 3; k++) {
                uint32_t v = indices[f*3+k];
                if (g2l[v] == UINT32_MAX) {
                    g2l[v] = (uint32_t)l2g.size(); l2g.push_back(v);
                    pos.insert(pos.end(), positions + v*3, positions + v*3 + 3);
                }
                idx.push_back(g2l[v]);
            }
        }
        for (uint32_t v : l2g) g2l[v] = UINT32_MAX;
        xatlas::MeshDecl decl;
        decl.vertexCount = (uint32_t)l2g.size();
        decl.vertexPositionData = pos.data();
        decl.vertexPositionStride = sizeof(float) * 3;
        decl.indexCount = (uint32_t)idx.size();
        decl.indexData = idx.data();
        decl.indexFormat = xatlas::IndexFormat::UInt32;
        if (xatlas::AddMesh(atlas, decl, (uint32_t)chunks.size()) != xatlas::AddMeshError::Success) {
            xatlas::Destroy(atlas); return nullptr;
        }
    }
    xatlas::ChartOptions chartOpts;
    xatlas::PackOptions packOpts;
    packOpts.padding = 4;
    packOpts.bilinear = true;
    xatlas::Generate(atlas, chartOpts, packOpts);

    uint32_t totalV = 0;
    for (uint32_t m = 0; m < atlas->meshCount; m++) totalV += atlas->meshes[m].vertexCount;
    XatlasResult* r = (XatlasResult*)malloc(sizeof(XatlasResult));
    r->vertexCount = totalV; r->indexCount = faceCount * 3;
    r->uv = (float*)malloc(sizeof(float) * totalV * 2);
    r->xref = (uint32_t*)malloc(sizeof(uint32_t) * totalV);
    r->indices = (uint32_t*)malloc(sizeof(uint32_t) * faceCount * 3);
    float w = (float)atlas->width, h = (float)atlas->height;
    uint32_t base = 0;
    for (uint32_t m = 0; m < atlas->meshCount; m++) {
        const xatlas::Mesh& mesh = atlas->meshes[m];
        for (uint32_t i = 0; i < mesh.vertexCount; i++) {
            r->uv[(base+i)*2] = mesh.vertexArray[i].uv[0] / w;
            r->uv[(base+i)*2+1] = mesh.vertexArray[i].uv[1] / h;
            r->xref[base+i] = localToGlobal[m][mesh.vertexArray[i].xref];
        }
        // Write each chunk's faces back to their original face slots.
        for (size_t j = 0; j < mesh.indexCount / 3; j++) {
            uint32_t f = faces[chunks[m].first + j];
            for (int k = 0; k < 3; k++) r->indices[f*3+k] = base + mesh.indexArray[j*3+k];
        }
        base += mesh.vertexCount;
    }
    xatlas::Destroy(atlas);
    return r;
}
extern "C" void xatlas_free(XatlasResult* r) { if (r) { free(r->uv); free(r->xref); free(r->indices); free(r); } }
