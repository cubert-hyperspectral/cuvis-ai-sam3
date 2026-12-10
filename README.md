<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cubert-hyperspectral/cuvis.sdk/main/branding/logo/banner_dark.png">
  <img alt="Cubert banner" src="https://raw.githubusercontent.com/cubert-hyperspectral/cuvis.sdk/main/branding/logo/banner.png">
</picture>

# CUVIS.AI SAM3

CUVIS.AI plugin that adapts SAM3 for CUVIS.AI stream-mode applications, bringing promptable segmentation and tracking to CUVIS.AI pipelines. Maintained by Cubert GmbH as part of the CUVIS.AI ecosystem.

## Capabilities

**Nodes**

- `SAM3TextPropagation`: text or concept-based object detection and tracking
- `SAM31TextPropagation`: the same on the SAM 3.1 Object Multiplex model; faster once several objects are tracked (needs CUDA and the `sam3.1` weights; a pipeline sets `weight_name: sam3.1` on the node)
- `SAM3BboxPropagation`: bounding-box prompt tracking
- `SAM3PointPropagation`: point prompt tracking
- `SAM3MaskPropagation`: mask or label-map based tracking
- `SAM3SegmentEverything`: prompt-free instance segmentation on a single frame
- `SAM3PointExpansion`: expands positive/negative click points into one object mask on a single frame

## Quick Start

For local development in this repository:

```bash
git clone https://github.com/cubert-hyperspectral/cuvis-ai-sam3.git
cd cuvis-ai-sam3
uv sync --all-extras
```

For CUVIS.AI usage examples, see the SAM3 object-tracking pipelines in [`cuvis-ai`](https://github.com/cubert-hyperspectral/cuvis-ai/tree/main/examples/object_tracking/sam3).

For the original upstream SAM3 repository README, installation details, research background, and example notebooks, see [README_original.md](README_original.md).

## Links

- **Documentation:** https://docs.cuvis.ai/latest/
- **Website:** https://www.cubert-hyperspectral.com/
- **Support:** http://support.cubert-hyperspectral.com/
- **Issues:** https://github.com/cubert-hyperspectral/cuvis-ai-sam3/issues
- **Changelog:** [CHANGELOG.md](CHANGELOG.md)
- **Original SAM3 README:** [README_original.md](README_original.md)

---

See [LICENSE](LICENSE) for repository licensing details.
