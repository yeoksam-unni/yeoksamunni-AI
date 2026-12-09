"""Image-processing engines shared by the filters.

warp     - moves landmark handles and bends the photo smoothly (shape filters)
shading  - adds highlight and shadow in a region (volume filters)   [not built yet]
skin     - blur, colour and frequency-separation edits (skin filters) [not built yet]

Filters are applied in that order: warp first, then shading, then skin.
"""
