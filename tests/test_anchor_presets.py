"""Preset inventory and byte-exact parsed baseline for bounded gender anchors.

The baseline covers every original YAML record at commit
fe3dc33bb0f19878106bc43e96b32066019ebfa3, before anchor fields were added.
Hashes deliberately exclude ONLY the two new fields; changing any existing
prompt character, numeric value, mode, record order or key fails the check.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

import yaml


PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
TEXT_FIELDS = ("target", "positive", "unconditional", "neutral")
NEW_FIELDS = {"anchor", "anchor_weight"}
AGE_PAIRS = (
    ("prompts-anima-aging_slider_fullbody.yaml", "prompts-anima-aging_slider_fullbody_male.yaml"),
    ("prompts-anima-deaging_slider_fullbody.yaml", "prompts-anima-deaging_slider_fullbody_male.yaml"),
)
BREAST = "prompts-anima-breast_size_slider_v4.yaml"
ACTIVE = {BREAST, *(name for pair in AGE_PAIRS for name in pair)}
BASELINE_SHA256 = {
    "archive/prompts-anima-age_slider_fullbody.yaml": "1538003e3cd15943a3ab25a0010add92a6a2ee3243077f55db03bbcc7a57ac39",
    "archive/prompts-anima-age_slider_fullbody_v2.yaml": "acf6375329a942c5254182e55803a539e4fdc5a40a9def51443e4c1da980b68c",
    "archive/prompts-anima-age_slider_fullbody_v3.yaml": "a2eff9908a19ce8b6f20cf6aaf0e979db6184eb338e32a734942b6a08042a59a",
    "archive/prompts-anima-age_slider_fullbody_v4.yaml": "1dc5812a7813b73d0061794a0f9adff88da55aa1bdc6609358fc819f6d8c9989",
    "archive/prompts-anima-age_slider_fullbody_v5.yaml": "f07d53ee330932d4ad3492e48ba254061aecce3b735a66f1389c296903760086",
    "archive/prompts-anima-age_slider_fullbody_v6.yaml": "0928d85d43f43b0574e70ce5da6d2cb8bfa213a9f585f8585e942ecba12a428f",
    "archive/prompts-anima-age_slider_fullbody_v7.yaml": "f3c1955091f5bd6cb73935b0b25acc544e842cc44e64b832a4d07174b0bc4e72",
    "archive/prompts-anima-age_slider_fullbody_v8.yaml": "bbb5ed167e34cedc7358ea56fce3786a22992313e80543d8b090b21c1f974f24",
    "archive/prompts-anima-breast_size_slider.yaml": "201fb5b883269431284bac31b8b10ccdc86546dc313678d771b8fb446cad7e3c",
    "archive/prompts-anima-breast_size_slider_v2.yaml": "506cf744f457f256e8d263795d7aea013f818357d0033c168c1c4dbac7c9e74d",
    "archive/prompts-anima-breast_size_slider_v3.yaml": "4a16b7264f7dc3455a07ef135dbbc000f7fabe55d23735787fec6ae06c4955a7",
    "prompts-anima-aging_slider_fullbody.yaml": "3031202aabd155c63ccbcf285664e67a37b5de4a9dde19e0c8e127061d572858",
    "prompts-anima-anger_intensity_slider.yaml": "8cb4728d73c381892b92de03faf196c8e44cb98c87f60fb3c7accd1634e5f90a",
    "prompts-anima-aura_intensity_slider.yaml": "ac923fa7f404713d838edefd35aaf22b04f494331def2ce34562afacb451ca12",
    "prompts-anima-background_detail_slider.yaml": "2c44181b5ec29cba1ce1bdbe1f6b7235e511fa4248d5d7a31143a525b8488d33",
    "prompts-anima-beam_thickness_slider.yaml": "b41ad0a65b3b1c65413ce2d568cc41fbd72e6e42c0a59cd51463b096867b07c1",
    "prompts-anima-blush_intensity_slider.yaml": "a94df94c698e36f00563759f5abc07117d54ce18a2b3334a3bed5fde873b86e5",
    "prompts-anima-breast_size_slider_v4.yaml": "d1853096c20c9b1c0b417c4d70f6ef64cfc7d4200ee1e7dc7b6f2b831ca7fbb6",
    "prompts-anima-chibi_style_slider.yaml": "25a5f1166e0d0fc62ab3fa291d280b9bcdef5d581234e707b71d0e07d6a0ff9c",
    "prompts-anima-clothing_fit_slider.yaml": "5910e3cfcd2fea2741097aaf66395e9a322f027793501bc6487f2010e78f9b78",
    "prompts-anima-clothing_fit_slider_v2.yaml": "57159d78d04be3e8e6c35e89a79322a88c1d772d182686262397ae59d4c832b7",
    "prompts-anima-clothing_fit_slider_v3.yaml": "0cef0fffc0b0c0e0905e9c7174f523ceb542ccc4d390cf8f531401d01a55ae87",
    "prompts-anima-collar_height_slider.yaml": "2ccef084ebbbc3fea51a19ef343f7792604ecb82d5edbd992f2e070e8b7629ba",
    "prompts-anima-deaging_slider_fullbody.yaml": "a10c52030d117f6035712f6bff4699127613de7460ccd0a7a2ff611f43ee40e7",
    "prompts-anima-debris_amount_slider.yaml": "dd47d7c747a419d74f60f3d3aa099100a30c690d05338ade0eae98911f278402",
    "prompts-anima-droplet_amount_slider.yaml": "8439f5b6ea990c5f19c6b820c7118200eb4ac50c7f1ec114548087bc16a16ffa",
    "prompts-anima-dust_cloud_density_slider.yaml": "1973ea31af3bed1900030af746f3c3284d6026e5479189d77fd4bdd44262aeb6",
    "prompts-anima-electric_arc_intensity_slider.yaml": "0b61a9f3c0032f7cd122909e0cc334c78b50043a8b9882f4bbbdc064d9f5644a",
    "prompts-anima-ember_amount_slider.yaml": "512a0ad5d9bebb483f2968dbc567f77b396726ac456d8f8d76cf5f173e22630a",
    "prompts-anima-emotion_valence_slider.yaml": "5b2dcf638dac97b9299fd63e4cca6c8909b17f103942de637bdc206d85c1b73d",
    "prompts-anima-energy_aura_intensity_slider.yaml": "5e67080105deec44ddd4da4eb9e77842917f209b1d1b74ab9f7c38dfb923d0f1",
    "prompts-anima-explosion_intensity_slider.yaml": "ab90ed26fd4f99fe949fb435274103f3a179fbb33ee4d32ebe37d6cc2c22015c",
    "prompts-anima-eye_openness_slider.yaml": "1ac67cb2ac5cdab735df6e09aef8188e28af40f6ed0f5cc7adcc5612643e8126",
    "prompts-anima-face_roundness_slider.yaml": "abb5e6217272e0ffbd7b2ba0f44cd650b570195bcb8fb2a0695398ae1d0e6f9a",
    "prompts-anima-flame_intensity_slider.yaml": "aa317dc468638bb3c6699e771e2bdd2b3458c9ed37292ac325dcbbca59a10e7a",
    "prompts-anima-fog_density_slider.yaml": "939f98672d8a26adf3c8b8f01bc34eba89d66310022c1c28d648934fb9cebfab",
    "prompts-anima-hair_messiness_slider.yaml": "da05d27ecfb4a8dd80abe392ee83cb6864560bc9fa6dd356b9d2267bb9628bfa",
    "prompts-anima-heat_haze_strength_slider.yaml": "43c1aa9c3389bd6693d0037184526160dbad2d31ec68ff03f5fa78ddd871cdee",
    "prompts-anima-impact_line_density_slider.yaml": "b6da7691660268b7921cf700e96b6102ad0c165e830936e88efc6dcee144c33a",
    "prompts-anima-laser_beam_intensity_slider.yaml": "68cd20c4f7daab906ce0414ba19219206b4eb849e051fc191bd40782096b4eaa",
    "prompts-anima-line_weight_slider.yaml": "5297287c16fd934888ab8336849aa202ca8cd9218ad1679a78d57dbbec5f5c52",
    "prompts-anima-magic_glow_intensity_slider.yaml": "1a4b93f5acc16ec0530454c175704fb16ab55d60236454aa82f4a25516f64a31",
    "prompts-anima-mature_face_slider.yaml": "0f613a73d389a9f299299cde5d7434652255ffff50b295bcf19704e52847bd68",
    "prompts-anima-motion_line_intensity_slider.yaml": "37e6b7eb19b7e2c5af058bdb0bef3a966587c8ca96dc7c37a5bc7bbf5a529f5b",
    "prompts-anima-outfit_decoration_slider.yaml": "65ae33890fd8457ada2e68bbd095d44a0d2dc41bf83d31fdcab61abc011cf885",
    "prompts-anima-particle_amount_slider.yaml": "e19b11969faddb295b7bd7fc01b5109f74a1a85251f0f735b5abdc60b0fd5bab",
    "prompts-anima-pastel_tone_slider.yaml": "f73bb6d5790733fcff326d9fe8815bea02957a6039b669fa36d8bdb8259a4906",
    "prompts-anima-pose_dynamism_slider.yaml": "68d8764ae6b25de6e128c1aacc09196eee4d6b591fb90016ec12ad9c4f986942",
    "prompts-anima-posture_uprightness_slider.yaml": "74eb0572a7e4a368de6ebc3141b2c5806f2be10b7aac3c1654295b28b4b39044",
    "prompts-anima-rain_intensity_slider.yaml": "28170c7d10160dd3ccba19c7bd7f77d68806d054da58e6678966ab7bedc1d26e",
    "prompts-anima-shockwave_strength_slider.yaml": "f7f50653ed32421206738f7023c70f7f11dbeec018576a11040bd6bc76e47a1a",
    "prompts-anima-skirt_length_slider.yaml": "41e9fbc89f3a147e4788913e40b4b080b3889284f2d26afb534f59ca4b716476",
    "prompts-anima-slash_trail_intensity_slider.yaml": "0435b61286798f1f2bc3bbd1b0d7d7e80330e2206585c840458d65b907419010",
    "prompts-anima-smile_intensity_slider.yaml": "68431f96aa3721204c1d17e81be30fbd09002ba64a89b5ff4e5d1d610d72cb4c",
    "prompts-anima-smoke_density_slider.yaml": "d952215301fdbf791351a94ec5b58bc94f78b4c7eeb4c6d5d9654dd84723dae7",
    "prompts-anima-spark_amount_slider.yaml": "f422dc07c200a71b8c87a15b9017475899f55efc508ebb754e54c4521080d455",
    "prompts-anima-steam_amount_slider.yaml": "b46a18f7060b1f3853075486f1957bbd3ab2f7678273017c6888a46f54ff4a78",
    "prompts-anima-waist_width_slider.yaml": "8668b31806fb6de35db507ded5d17d0dc4eac201e559453f0cf4ba169f5c8900",
    "prompts-anima-water_splash_intensity_slider.yaml": "336c61b76c3e305652f05fb40d16deaf906db39cf230e560796108d7e9b68b25"
}


def read_records(name):
    return yaml.safe_load((PROMPTS / name).read_text(encoding="utf-8"))


def male_counterpart(text):
    for female, male in (
        ("adult woman", "adult man"),
        ("elderly woman", "elderly man"),
        ("aged feminine face", "aged masculine face"),
        ("young girl", "young boy"),
    ):
        text = text.replace(female, male)
    return text


class AnchorPresetTests(unittest.TestCase):
    def test_inventory_retains_existing_paths_and_adds_only_male_age_presets(self):
        actual = {str(path.relative_to(PROMPTS)) for path in PROMPTS.rglob("*.yaml")}
        expected = set(BASELINE_SHA256) | {pair[1] for pair in AGE_PAIRS}
        self.assertEqual(actual, expected)
        self.assertEqual(len([name for name in actual if "/" not in name]), 50)
        self.assertEqual(len([name for name in actual if name.startswith("archive/")]), 11)

    def test_every_existing_parsed_value_is_unchanged_except_new_anchor_fields(self):
        for name, expected_hash in BASELINE_SHA256.items():
            with self.subTest(name=name):
                unchanged = [
                    {key: value for key, value in record.items() if key not in NEW_FIELDS}
                    for record in read_records(name)
                ]
                actual_hash = hashlib.sha256(json.dumps(
                    unchanged, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")).hexdigest()
                self.assertEqual(actual_hash, expected_hash)

    def test_only_five_selected_presets_have_nonempty_single_anchors_and_weight_one(self):
        actual_active = set()
        for path in PROMPTS.rglob("*.yaml"):
            name = str(path.relative_to(PROMPTS))
            for index, record in enumerate(read_records(name)):
                with self.subTest(name=name, index=index):
                    self.assertIn("anchor_weight", record)
                    if name in ACTIVE:
                        actual_active.add(name)
                        self.assertEqual(record.get("anchor_weight"), 1.0)
                        self.assertIsInstance(record.get("anchor"), str)
                        self.assertTrue(record.get("anchor", "").strip())
                        self.assertIn("fully clothed", record["anchor"])
                    else:
                        self.assertEqual(record.get("anchor_weight"), 0.0)
                        self.assertNotIn("anchor", record)
        self.assertEqual(actual_active, ACTIVE)

    def test_male_age_texts_change_only_gender_cues_and_preserve_settings(self):
        for female_name, male_name in AGE_PAIRS:
            self.assertTrue((PROMPTS / male_name).is_file(), male_name)
            female_records = read_records(female_name)
            male_records = read_records(male_name)
            self.assertEqual(len(female_records), 8)
            self.assertEqual(len(male_records), 8)
            for index, (female, male) in enumerate(zip(female_records, male_records)):
                with self.subTest(name=male_name, index=index):
                    self.assertEqual(set(female), set(male))
                    for field in TEXT_FIELDS:
                        self.assertEqual(male[field], male_counterpart(female[field]))
                        self.assertIn("fully clothed", male[field])
                    for field in set(female) - set(TEXT_FIELDS) - NEW_FIELDS:
                        self.assertEqual(male[field], female[field])
                    self.assertEqual(male["target"], male["unconditional"])
                    self.assertEqual(male["target"], male["neutral"])
                    self.assertIn("adult man", male["target"])
                    if "deaging" in male_name:
                        self.assertIn("young boy, toddler", male["positive"])
                        self.assertIn("young girl, toddler", female["positive"])
                        self.assertIn("larger head relative to body", male["positive"])
                        self.assertIn("short arms and legs", male["positive"])
                    else:
                        self.assertIn("elderly man, aged masculine face", male["positive"])
                        self.assertIn("facial wrinkles", male["positive"])

    def test_age_anchors_match_opposite_gender_adult_baseline_record_for_record(self):
        for female_name, male_name in AGE_PAIRS:
            self.assertTrue((PROMPTS / male_name).is_file(), male_name)
            for index, (female, male) in enumerate(zip(read_records(female_name), read_records(male_name))):
                with self.subTest(name=female_name, index=index):
                    self.assertEqual(female.get("anchor"), male["target"])
                    self.assertEqual(male.get("anchor"), female["target"])
                    self.assertIn("adult man", female.get("anchor", ""))
                    self.assertIn("adult woman", male.get("anchor", ""))
                    for anchor in (female["anchor"], male["anchor"]):
                        self.assertNotIn("toddler", anchor)
                        self.assertNotIn("elderly", anchor)

    def test_breast_v4_anchor_is_matched_adult_man_without_size_objective(self):
        for index, record in enumerate(read_records(BREAST)):
            with self.subTest(index=index):
                expected = record["target"].replace("1girl", "1boy").replace("adult woman", "adult man")
                expected = expected.replace(", moderate bust volume under clothing", "")
                self.assertEqual(record.get("anchor"), expected)
                self.assertIn("adult man", record.get("anchor", ""))
                self.assertIn("nonsexual", record.get("anchor", ""))
                self.assertNotIn("bust volume", record.get("anchor", ""))

    def test_active_modes_dimensions_guidance_and_record_splits_are_retained(self):
        for name in ACTIVE:
            with self.subTest(name=name):
                self.assertTrue((PROMPTS / name).is_file(), name)
                self.assertIn("direction_loss=enhance_only", (PROMPTS / name).read_text())
                records = read_records(name)
                self.assertEqual(len(records), 8)
                for record in records:
                    self.assertEqual(record["action"], "enhance")
                    self.assertEqual(record["batch_size"], 1)
                    self.assertEqual(record["guidance_scale"], 2.0 if name == BREAST else 1.0)
                    self.assertEqual((record["width"], record["height"]),
                                     (896, 1152) if name == BREAST else (1024, 1024))
                for index, record in enumerate(records):
                    if name != BREAST:
                        expected_frame = "upper body" if index in (4, 5) else "uncropped full body"
                        self.assertIn(expected_frame, record["target"])


if __name__ == "__main__":
    unittest.main()
