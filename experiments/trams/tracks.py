"""Tram tracks (railway=tram) from the OSM extract, in S-JTSK, saved as WKT lines with their OSM ids."""
import json, osmium, shapely
from paths import DATA, ROOT
import numpy as np
from pyproj import Transformer
to = Transformer.from_crs(4326, 5514, always_xy=True)
out = []
class H(osmium.SimpleHandler):
    def way(self, w):
        if w.tags.get("railway") != "tram" or w.tags.get("tunnel") == "yes":
            return
        try:
            ll = np.array([(n.lon, n.lat) for n in w.nodes])
        except osmium.InvalidLocationError:
            return
        x, y = to.transform(ll[:, 0], ll[:, 1])
        out.append(dict(id=w.id, bridge=w.tags.get("bridge") == "yes", layer=w.tags.get("layer"),
                        wkt=shapely.to_wkt(shapely.LineString(np.column_stack([x, y])), rounding_precision=2)))
H().apply_file(str(ROOT / "data/osm/Prag.osm.pbf"), locations=True)
DATA.mkdir(parents=True, exist_ok=True)
(DATA / "tracks.json").write_text(json.dumps(out))
print(len(out), "tram ways,", round(sum(shapely.from_wkt(t["wkt"]).length for t in out) / 1000), "km")
