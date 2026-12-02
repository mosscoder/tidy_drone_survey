"""The seam check leaves out a seam far from every photo position (Kyle, 2026-12-02; mpg-aerial-pipeline issue 85).

A map reaches past where its photos were taken. Out there the ground was seen only at a slant, so two maps that meet
there are both smeared, and the offset measured between them is not a shift. seam_merge records how far each seam's
line is from the nearest photo position of any input (`photo_m`), and the seam tripwire does not check a seam
farther than `[stitch] tripwire_photo_m` (60 m) from every photo.

Checked here: the tripwire with and without the distance, the setting, the log lines, and a whole stitch of three
flights. In the stitch the distance is recorded whenever positions are given (with a recycled ownership too), it is
None without them, and the map is the same pixel for pixel with and without them."""
import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter

import tidysurvey.config as C
import tidysurvey.merge as M
import tidysurvey.validate as V


def _rep(*seams):
    return dict(n_seams=len(seams), seams=[dict(s) for s in seams])


FAR = dict(pair="02-07", residual_cm=29.2, photo_m=114.3)          # the spring 2026 multispectral seam
NEAR = dict(pair="05-09", residual_cm=11.1, photo_m=3.2)


class Tripwire(unittest.TestCase):
    def test_a_seam_far_from_every_photo_is_skipped_and_listed(self):
        r = V.seam_tripwire(_rep(FAR, NEAR), max_cm=20.0, photo_m=60.0)
        self.assertTrue(r["ok"]); r.assert_ok()
        self.assertEqual(r["breaches"], [])
        self.assertEqual(r["skipped"], [dict(pair="02-07", residual_cm=29.2, photo_m=114.3)])
        self.assertEqual((r["max_cm"], r["photo_m"], r["n_seams"]), (20.0, 60.0, 2))

    def test_the_default_limit_is_60_m(self):
        self.assertTrue(V.seam_tripwire(_rep(FAR))["ok"])
        self.assertFalse(V.seam_tripwire(_rep(dict(FAR, photo_m=59.9)))["ok"])

    def test_a_seam_near_a_photo_is_checked(self):
        r = V.seam_tripwire(_rep(dict(FAR, photo_m=17.4)), max_cm=20.0, photo_m=60.0)
        self.assertFalse(r["ok"])
        self.assertEqual(r["breaches"], [dict(pair="02-07", residual_cm=29.2)])
        self.assertEqual(r["skipped"], [])
        with self.assertRaises(AssertionError):
            r.assert_ok()

    def test_a_seam_at_the_limit_is_checked(self):
        self.assertFalse(V.seam_tripwire(_rep(dict(FAR, photo_m=60.0)), max_cm=20.0, photo_m=60.0)["ok"])

    def test_a_seam_with_no_distance_is_checked_as_before(self):
        for seam in (dict(pair="02-07", residual_cm=29.2), dict(pair="02-07", residual_cm=29.2, photo_m=None)):
            r = V.seam_tripwire(_rep(seam), max_cm=20.0, photo_m=60.0)
            self.assertFalse(r["ok"], seam)
            self.assertEqual(r["breaches"], [dict(pair="02-07", residual_cm=29.2)])
            self.assertEqual(r["skipped"], [])
        r = V.seam_tripwire(_rep(dict(pair="00-01", residual_cm=1.5), dict(pair="01-02", residual_cm=None)))
        self.assertTrue(r["ok"]); self.assertEqual((r["breaches"], r["skipped"]), ([], []))

    def test_a_skipped_seam_does_not_hide_another_breach(self):
        r = V.seam_tripwire(_rep(FAR, dict(NEAR, residual_cm=25.0)), max_cm=20.0, photo_m=60.0)
        self.assertFalse(r["ok"])
        self.assertEqual(r["breaches"], [dict(pair="05-09", residual_cm=25.0)])
        self.assertEqual([s["pair"] for s in r["skipped"]], ["02-07"])
        with self.assertRaises(AssertionError) as err:              # the failure names both
            r.assert_ok()
        self.assertIn("05-09", str(err.exception)); self.assertIn("skipped", str(err.exception))

    def test_the_limit_can_be_moved_or_turned_off(self):
        self.assertFalse(V.seam_tripwire(_rep(FAR), max_cm=20.0, photo_m=120.0)["ok"])
        self.assertFalse(V.seam_tripwire(_rep(FAR), max_cm=20.0, photo_m=None)["ok"])
        self.assertTrue(V.seam_tripwire(_rep(dict(FAR, photo_m=17.4)), max_cm=20.0, photo_m=10.0)["ok"])

    def test_a_report_file_is_read(self):
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "stitch.json")
            with open(p, "w") as fh:
                json.dump(_rep(FAR, NEAR), fh)
            self.assertEqual([s["pair"] for s in V.seam_tripwire(p)["skipped"]], ["02-07"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class Setting(unittest.TestCase):
    def _load(self, extra=""):
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "survey.toml")
            with open(p, "w") as fh:
                fh.write('survey = "t"\ngeoreferencing = "gcp"\n' + extra)
            return C.load(p, resolve_auto=False)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_default(self):
        self.assertEqual(C.StitchCfg().tripwire_photo_m, 60.0)
        self.assertEqual(self._load().stitch.tripwire_photo_m, 60.0)
        self.assertEqual(self._load("[stitch]\nband_width_m = 10.0\n").stitch.tripwire_photo_m, 60.0)

    def test_set_in_the_config(self):
        cfg = self._load("[stitch]\ntripwire_photo_m = 80\n")
        self.assertEqual(cfg.stitch.tripwire_photo_m, 80.0)
        self.assertIsInstance(cfg.stitch.tripwire_photo_m, float)
        self.assertEqual(cfg.stitch.seam_tripwire_cm, 20.0)        # the misfit limit is its own setting


SEAM = dict(pair="02-07", ij=[2, 7], seam_m=15.9, med_offset_cm=36.4, over50_m=0.5, residual_cm=14.5, mix_on_line=0.22)
OLD_LINE = "    seam 02-07: 16 m, offset median 36.4 cm, 0.5 m over 50 cm, split misfit 14.5 cm, mix on the line 0.22"
OLD_WARNING = ("    WARNING seam 02-07: its two flights are not mixed on the seam line "
               "(the smaller share is 0.22; 0.5 is half and half), so it has no fade")


class LogLines(unittest.TestCase):
    def test_without_a_distance_the_lines_are_the_old_ones(self):
        for rec in (SEAM, dict(SEAM, photo_m=None)):
            self.assertEqual(M._seam_log(rec, 60.0), [OLD_LINE, OLD_WARNING])
        self.assertEqual(M._seam_log(dict(SEAM, mix_on_line=0.5), 60.0), [OLD_LINE.replace("0.22", "0.5")])

    def test_a_far_seam_is_said_to_be_not_checked_and_gets_no_fade_warning(self):
        lines = M._seam_log(dict(SEAM, photo_m=114.3), 60.0)
        self.assertEqual(lines[0], OLD_LINE + ", nearest photo 114.3 m")
        self.assertEqual(len(lines), 2)
        self.assertIn("more than 60 m from every photo position", lines[1])
        self.assertIn("not checked", lines[1])
        self.assertFalse(any("WARNING" in ln for ln in lines))

    def test_a_near_seam_keeps_its_fade_warning(self):
        self.assertEqual(M._seam_log(dict(SEAM, photo_m=17.4), 60.0), [OLD_LINE + ", nearest photo 17.4 m", OLD_WARNING])
        self.assertEqual(M._seam_log(dict(SEAM, photo_m=60.0), 60.0)[1], OLD_WARNING)       # at the limit: still checked
        self.assertEqual(M._seam_log(dict(SEAM, photo_m=114.3), None)[1], OLD_WARNING)      # no limit: every seam checked


class PhotoTree(unittest.TestCase):
    def test_no_positions_no_tree(self):
        for photos in (None, {}, {"a": np.zeros((0, 2))}, {"other": np.array([[1.0, 2.0]])}):
            self.assertIsNone(M._photo_tree(["a", "b"], photos), photos)

    def test_every_inputs_positions_are_in_it(self):
        tree = M._photo_tree(["a", "b"], {"a": np.array([[0.0, 0.0]]), "b": np.array([[10.0, 0.0], [20.0, 0.0]])})
        self.assertEqual(tree.n, 3)
        tree = M._photo_tree(["a"], {"a": np.array([[0.0, 0.0], [np.nan, 5.0], [np.inf, 5.0]])})     # not numbers: left out
        self.assertEqual(tree.n, 1)
        self.assertIsNone(M._photo_tree(["a"], {"a": np.array([[np.nan, np.nan]])}))

    def test_the_distance_is_from_the_lines_cell_centers(self):
        from affine import Affine
        tr = Affine.translation(100.0, 500.0) * Affine.scale(2.0, -2.0)        # 2 m cells, top left at (100, 500)
        line = np.zeros((50, 80), bool)
        line[10, 20:30] = True                                                  # centers: x 141 to 159, y 479
        tree = M._photo_tree(["a"], {"a": np.array([[141.0, 400.0], [300.0, 479.0]])})
        self.assertAlmostEqual(M._line_photo_m(line, tr, tree), 79.0)           # straight below the line's west end
        line[40, 70] = True                                                     # center (241, 419): the photo at (300, 479)
        self.assertAlmostEqual(M._line_photo_m(line, tr, tree), 79.0)
        tree = M._photo_tree(["a"], {"a": np.array([[241.0, 409.0]])})
        self.assertAlmostEqual(M._line_photo_m(line, tr, tree), 10.0)


W, H, RES = 1200, 900, 0.2                    # 240 m by 180 m
CRS = "EPSG:32611"
PHOTO = (70.0, 170.0)                         # one photo, in m0's north: 50 m from the m0-m1 seam, about 94 m from the others


def _inputs(tmp):
    """Three flights of one textured ground that meet at a triple junction near (120 m, 90 m): m0 in the west, m1 in
    the northeast, m2 in the southeast. The m0-m1 seam runs north from the junction, m0-m2 south, m1-m2 east."""
    rng = np.random.default_rng(3)
    g = sum(gaussian_filter(rng.normal(size=(H, W)), s) for s in (1.5, 4.0, 12.0))
    g = ((g - g.min()) / (g.max() - g.min())).astype(np.float32)
    rgb = np.clip(np.stack([g * 200 + 20, g * 170 + 40, (1 - g) * 150 + 50]), 1, 255)
    cols = np.arange(W)[None, :].repeat(H, 0); rows = np.arange(H)[:, None].repeat(W, 1)
    masks = {"m0": cols < 700, "m1": (cols > 500) & (rows < 500), "m2": (cols > 500) & (rows > 400)}
    out = []
    for name, mask in masks.items():
        p = f"{tmp}/{name}.tif"
        with rasterio.open(p, "w", driver="GTiff", width=W, height=H, count=4, dtype="uint8", crs=CRS,
                           transform=from_origin(0, H * RES, RES, RES), tiled=True, compress="zstd") as d:
            d.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
            d.write((rgb * mask).astype(np.uint8), [1, 2, 3]); d.write(np.where(mask, 255, 0).astype(np.uint8), 4)
        out.append((name, p))
    return out


def _expected(own_tif, i, j):
    """The distance from the seam of inputs i and j to PHOTO, straight from the ownership raster: the smallest
    distance from the center of a cell on the line (a cell of one beside a cell of the other, in the seam band)."""
    with rasterio.open(own_tif) as s:
        cat, own, tr = s.read(1), s.read(2), s.transform
    A, B = own == i + 1, own == j + 1
    line = np.zeros(own.shape, bool)
    beside = (A[:, :-1] & B[:, 1:]) | (B[:, :-1] & A[:, 1:]); line[:, :-1] |= beside; line[:, 1:] |= beside
    above = (A[:-1] & B[1:]) | (B[:-1] & A[1:]); line[:-1] |= above; line[1:] |= above
    line &= cat == own.max() + 1                                    # the seam band's value: where two maps have data
    rr, cc = np.nonzero(line)
    x, y = tr * (cc + 0.5, rr + 0.5)
    return float(np.hypot(x - PHOTO[0], y - PHOTO[1]).min())


class Stitch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="seam_photos_")
        cls.inputs = _inputs(cls.tmp)
        cls.photos = {"m0": np.array([PHOTO])}                      # m1 and m2 have none: any input's photo counts
        cls.own = f"{cls.tmp}/own.tif"
        kw = dict(res=RES, block=1024)
        cls.rep_plain = M.seam_merge(cls.inputs, f"{cls.tmp}/plain.tif", ownership_out=cls.own, log=lambda m: None, **kw)
        cls.rep_same = M.seam_merge(cls.inputs, f"{cls.tmp}/same.tif", owner_in=cls.own, log=lambda m: None, **kw)
        cls.lines = []
        cls.rep_photos = M.seam_merge(cls.inputs, f"{cls.tmp}/photos.tif", owner_in=cls.own, photos=cls.photos,
                                      ownership_out=f"{cls.tmp}/own_photos.tif", log=cls.lines.append, **kw)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_no_positions_no_distance(self):
        for rep in (self.rep_plain, self.rep_same):
            self.assertEqual(rep["n_seams"], 3)
            self.assertEqual([s["photo_m"] for s in rep["seams"]], [None, None, None])
            self.assertTrue(all("photo_m" in s for s in rep["seams"]))

    def test_the_distance_is_recorded_with_a_recycled_ownership(self):
        got = {s["pair"]: s["photo_m"] for s in self.rep_photos["seams"]}
        self.assertEqual(sorted(got), ["m0-m1", "m0-m2", "m1-m2"])
        self.assertIsNone(self.rep_photos["photo_owner"])           # the ownership was recycled, not worked out from the photos
        for pair, (i, j) in {"m0-m1": (0, 1), "m0-m2": (0, 2), "m1-m2": (1, 2)}.items():
            self.assertAlmostEqual(got[pair], _expected(self.own, i, j), delta=0.06, msg=pair)   # recorded to 0.1 m
        self.assertTrue(45 <= got["m0-m1"] <= 55, got)              # the seam passes 50 m east of the photo
        self.assertTrue(85 <= got["m0-m2"] <= 100, got)             # these two start at the junction, about 94 m away
        self.assertTrue(85 <= got["m1-m2"] <= 100, got)

    def test_the_map_is_the_same_with_and_without_positions(self):
        with rasterio.open(f"{self.tmp}/same.tif") as a, rasterio.open(f"{self.tmp}/photos.tif") as b:
            self.assertEqual(a.profile, b.profile)
            self.assertTrue(np.array_equal(a.read(), b.read()))
        with rasterio.open(self.own) as a, rasterio.open(f"{self.tmp}/own_photos.tif") as b:
            self.assertTrue(np.array_equal(a.read(2), b.read(2)))   # and the same ground to each flight
        for s, p in zip(self.rep_same["seams"], self.rep_photos["seams"]):
            self.assertEqual({k: v for k, v in p.items() if k != "photo_m"}, {k: v for k, v in s.items() if k != "photo_m"})

    def test_the_tripwire_skips_the_seams_far_from_the_photo(self):
        r = V.seam_tripwire(self.rep_photos, max_cm=20.0, photo_m=60.0)
        self.assertEqual(sorted(s["pair"] for s in r["skipped"]), ["m0-m2", "m1-m2"])
        self.assertEqual(len(V.seam_tripwire(self.rep_photos, max_cm=20.0, photo_m=40.0)["skipped"]), 3)
        self.assertEqual(V.seam_tripwire(self.rep_same, max_cm=20.0, photo_m=60.0)["skipped"], [])

    def test_the_log_says_which_seams_are_not_checked(self):
        said = [ln for ln in self.lines if "not checked" in ln]
        self.assertEqual(len(said), 2)
        self.assertTrue(all("more than 60 m from every photo position" in ln for ln in said))
        self.assertEqual(sum("nearest photo" in ln for ln in self.lines), 3)

    def test_the_distance_is_recorded_when_the_photos_decide_the_ownership(self):
        rep = M.seam_merge(self.inputs, f"{self.tmp}/by_photos.tif", res=RES, block=1024, photos=self.photos,
                           log=lambda m: None)
        self.assertIsNotNone(rep["photo_owner"])
        self.assertTrue(rep["seams"])
        self.assertTrue(all(isinstance(s["photo_m"], float) for s in rep["seams"]))


if __name__ == "__main__":
    unittest.main()
