# Example photographs

All three photographs are from [The Metropolitan Museum of Art Open Access](https://www.metmuseum.org/about-the-met/policies-and-documents/open-access)
collection, marked public domain (CC0). They were scaled down to at most 2000 pixels on the long side.

| File | Object | Source |
|---|---|---|
| `children_with_goat.jpg` | *Children and Satyr Children Sporting with a Goat*, terracotta, ca. 1781 | [metmuseum.org/art/collection/search/202274](https://www.metmuseum.org/art/collection/search/202274) |
| `carved_wood_panel.jpg` | *Carved Wood Panel*, 8th-9th century | [metmuseum.org/art/collection/search/448934](https://www.metmuseum.org/art/collection/search/448934) |
| `horseman.jpg` | *Relief Panel* (horseman), 13th century | [metmuseum.org/art/collection/search/463633](https://www.metmuseum.org/art/collection/search/463633) |

## Commands

Run from the repository folder after `photo-to-relief models --download`.

```text
photo-to-relief photo examples/children_with_goat.jpg --width 1200 --corners "55,78;1725,72;1725,598;55,600"

photo-to-relief photo examples/carved_wood_panel.jpg --width 900 --corners "90,105;1895,105;1895,570;90,570"

photo-to-relief photo examples/horseman.jpg --width 600 --corners "200,100;1560,100;1560,1770;200,1770" --mask "150,0;1755,0;1755,2000;1575,2000;1575,720;1540,700;1460,600;1348,500;1235,400;1150,300;1080,200;960,92;150,92"
```

The horseman's top right corner is broken off, so the grey museum background shows through; the
`--mask` outline covers it and it is filled from the stone around it.

Each run writes `relief.stl`, `heightmap_16bit.png`, `comparison.png` and `report.txt` into a folder
next to the photograph. With the defaults (20 mm deep, 6 mm ball-nose tool) all three reach the
whole surface with the tool and give valid, watertight solids.
