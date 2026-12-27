#include "LightTree.h"
#include "Sampling.h"
#include "optixPathTracer.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>

#include <tbb/parallel_invoke.h>

namespace pbrt {
// BVHLightSampler Method Definitions
LightTreeSampler::LightTreeSampler(std::vector<GenericLight> &lights) {

    if (lights.size() > size_t(INT_MAX) / 2)
        throw std::length_error("Too many lights for light-tree indices");
    lightCount = uint32_t(lights.size());
    lightLeafIndices.resize(lights.size(), UINT_MAX);
    std::vector<std::pair<int, LightBounds>> bvhLights{};
    bvhLights.reserve(lights.size());

    for (size_t i = 0; i < lights.size(); ++i) {
        
        auto& light = lights[i];
        LightBounds lightBounds = light.bounds();

        // Keep invalid inputs out of the split buckets and compact bounds.
        const auto& bounds = lightBounds.bounds;
        const auto merged = Union(rootBounds, bounds);
        bool valid = LightSelection::positiveFinite(lightBounds.phi) &&
                     LightSelection::positiveFinite(lengthSquared(lightBounds.w)) &&
                     fabsf(lightBounds.cosTheta_o) <= 1 && fabsf(lightBounds.cosTheta_e) <= 1;
        // A zero span is valid for points and planes. Even finite endpoints can overflow the span.
        for (int d = 0; d < 3; ++d)
            valid &= bounds.pMin[d] <= bounds.pMax[d] && std::isfinite(merged.pMax[d] - merged.pMin[d]);
        if (valid) {
            bvhLights.push_back(std::make_pair((int)i, lightBounds));
            rootBounds = merged;
        }
    }
    if (!bvhLights.empty()) {
        nodes.resize(2 * bvhLights.size() - 1);
        buildTree(lights.data(), bvhLights, 0, bvhLights.size(), 0, UINT_MAX);
    }
}

std::pair<int, LightBounds> LightTreeSampler::buildTree(
            const GenericLight* lights, std::vector<std::pair<int, LightBounds>> &bvhLights,
            int start, int end, int nodeIndex, uint32_t parentIndex) {
        
    DCHECK(start < end);
    // Initialize leaf node if only a single light remains
    if (end - start == 1) {
        CompactLightBounds cb(bvhLights[start].second, rootBounds);
        int lightIndex = bvhLights[start].first;
        nodes[nodeIndex] = LightTreeNode::MakeLeaf(lightIndex, cb, lights[lightIndex]);
        nodes[nodeIndex].parentOffset = parentIndex == UINT_MAX ? 0 : uint32_t(nodeIndex) - parentIndex;

        lightLeafIndices.at(lightIndex) = nodeIndex;
        return {nodeIndex, bvhLights[start].second};
    }

    // Choose split dimension and position using modified SAH
    // Compute bounds and centroid bounds for lights
    Bounds3f bounds, centroidBounds;
    for (int i = start; i < end; ++i) {
        const LightBounds &lb = bvhLights[i].second;
        bounds = Union(bounds, lb.bounds);
        centroidBounds = Union(centroidBounds, lb.centroid());
    }

    float minCost = INFINITY;
    int minCostSplitBucket = -1, minCostSplitDim = -1;
    constexpr int nBuckets = 12;
    for (int dim = 0; dim < 3; ++dim) {
        // Compute minimum cost bucket for splitting along dimension _dim_
        if (centroidBounds.pMax[dim] == centroidBounds.pMin[dim])
            continue;
        // Compute _LightBounds_ for each bucket
        LightBounds bucketLightBounds[nBuckets];
        for (int i = start; i < end; ++i) {
            Vector3f pc = bvhLights[i].second.centroid();
            int b = nBuckets * centroidBounds.offset(pc)[dim];
            if (b == nBuckets)
                b = nBuckets - 1;
            DCHECK(b >= 0);
            DCHECK(b < nBuckets);
            bucketLightBounds[b] = Union(bucketLightBounds[b], bvhLights[i].second);
        }

        // Compute costs for splitting lights after each bucket
        // Reuse the left fold without changing PBRT's ascending merge order.
        // Direction-cone union is not associative; retain the right-side order.
        LightBounds prefix[nBuckets];
        prefix[0] = bucketLightBounds[0];
        for (int i = 1; i < nBuckets; ++i)
            prefix[i] = Union(prefix[i-1], bucketLightBounds[i]);
        float cost[nBuckets - 1]{};
        for (int i = 0; i < (nBuckets - 1); ++i) {
            // Find _LightBounds_ for lights below and above bucket split
            LightBounds b0 = prefix[i], b1;
            for (int j = (i + 1); j < nBuckets; ++j)
                b1 = Union(b1, bucketLightBounds[j]);

            // Compute final light split cost for bucket
            cost[i] = EvaluateCost(b0, bounds, dim) + EvaluateCost(b1, bounds, dim);
        }

        // Find light split that minimizes SAH metric
        for (int i = 1; i < (nBuckets - 1); ++i) {
            if (cost[i] > 0 && cost[i] < minCost) {
                minCost = cost[i];
                minCostSplitBucket = i;
                minCostSplitDim = dim;
            }
        }
    }

    // Partition lights according to chosen split
    int mid;
    if (minCostSplitDim == -1)
        mid = (start + end) / 2;
    else {
        const auto *pmid = std::partition(
            &bvhLights[start], &bvhLights[end - 1] + 1,
            [=](const std::pair<int, LightBounds> &l) {
                int b = nBuckets *
                        centroidBounds.offset(l.second.centroid())[minCostSplitDim];
                if (b == nBuckets)
                    b = nBuckets - 1;
                DCHECK(b >= 0);
                DCHECK(b < nBuckets);
                return b <= minCostSplitBucket;
            });
        mid = pmid - &bvhLights[0];
        if (mid == start || mid == end)
            mid = (start + end) / 2;
        DCHECK(mid > start && mid < end);
    }

    // A subtree with n leaves has 2*n-1 nodes. Reserve disjoint preorder ranges
    // so sibling tasks write the same indices as the serial builder.
    const int rightIndex = nodeIndex + 2 * (mid - start);
    std::pair<int, LightBounds> child0, child1;
    auto buildLeft = [&] { child0 = buildTree(lights, bvhLights, start, mid, nodeIndex + 1, nodeIndex); };
    auto buildRight = [&] { child1 = buildTree(lights, bvhLights, mid, end, rightIndex, nodeIndex); };
    if (end - start >= 4096) {
        // Propagate the caller's FP controls; never publish a cancelled partial tree.
        tbb::task_group_context context(tbb::task_group_context::isolated,
                                        tbb::task_group_context::fp_settings);
        tbb::parallel_invoke(buildLeft, buildRight, context);
    } else {
        buildLeft();
        buildRight();
    }
    DCHECK(nodeIndex + 1 == child0.first);

    // Initialize interior node and return node index and bounds
    LightBounds lb = Union(child0.second, child1.second);
    CompactLightBounds cb(lb, rootBounds);
    nodes[nodeIndex] = LightTreeNode::MakeInterior(child1.first, cb);
    nodes[nodeIndex].parentOffset = parentIndex == UINT_MAX ? 0 : uint32_t(nodeIndex) - parentIndex;
    return {nodeIndex, lb};
}

}
