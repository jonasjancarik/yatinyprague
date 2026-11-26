"""The 2048 painting keeps the geographic grid and old prompt embeddings usable."""
import io
import json
import os
import re
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from contextlib import closing
from unittest import mock

import numpy as np
from PIL import Image
from safetensors.numpy import save

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'client'))
sys.path.insert(0,str(ROOT/'pipeline'))
import paint_client as pc


class Resolution(unittest.TestCase):
    def test_2048_reference_survives_diffusers_internal_one_megapixel_cap(self):
        from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor
        untouched=Flux2ImageProcessor()
        pipe=SimpleNamespace(image_processor=Flux2ImageProcessor())
        reference=Image.new('RGB',(2048,2048))
        self.assertEqual(untouched._resize_to_target_area(reference,1024**2).size,(1024,1024))
        pc.configure_reference_resolution(pipe)
        self.assertEqual(pipe.image_processor._resize_to_target_area(reference,1024**2).size,(2048,2048))
        self.assertEqual(untouched._resize_to_target_area(reference,1024**2).size,(1024,1024))
        oversized=Image.new('RGB',(4096,4096))
        self.assertEqual(pipe.image_processor._resize_to_target_area(oversized,1024**2).size,(2048,2048))

    def test_prompt_embeddings_from_1024_recipe_do_not_need_regeneration(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pc,'CACHE',Path(tmp)):
            path=Path(tmp)/pc.EMBEDS
            path.write_bytes(save({'prompt_embeds':np.zeros((2,3),np.float32)},metadata={'pipeline':pc.EMBEDS_PIPELINE}))
            server=mock.Mock()
            self.assertEqual(pc.plain_embeds(server),path)
            server.request.assert_not_called()

    def test_coordinator_and_painter_agree_without_changing_geography(self):
        project=json.loads((ROOT/'project.json').read_text())
        config=json.loads(re.sub(r'^\s*//.*$','',(ROOT/'coordinator/wrangler.jsonc').read_text(),flags=re.M))
        self.assertEqual(pc.FRAME_PX,2048)
        self.assertEqual(project['paint']['size'],2048)
        self.assertEqual(project['frame_px'],1024)
        self.assertEqual(project['step_px'],768)
        self.assertEqual(project['paint']['pipeline'],pc.PIPELINE)
        self.assertEqual(config['vars']['PIPELINE'],pc.PIPELINE)
        self.assertNotEqual(pc.PIPELINE,pc.EMBEDS_PIPELINE)

    def test_published_main_map_keeps_2048_pixels_and_accepts_legacy_images(self):
        with mock.patch.dict(os.environ,{'YATINYPRAGUE_ADMIN_TOKEN':'test-only'}):
            import admin
        for image_size in (1024,2048):
            with tempfile.TemporaryDirectory() as tmp:
                frames=[{'id':'h0_f0_0','i':0,'j':0,'status':'accepted','r':1}]
                image=Image.new('RGB',(image_size,image_size),(80,120,160))
                data=io.BytesIO();image.save(data,format='WEBP',lossless=True)
                def request(method,path,**kwargs):
                    if path=='/api/frames':
                        return mock.Mock(json=lambda:frames)
                    return mock.Mock(content=data.getvalue())
                with mock.patch.object(admin,'call',side_effect=request),mock.patch.object(admin,'ROOT',Path(tmp)):
                    tiles=admin.map_tiles('h0','flux')
                    painting=tiles.painting(frames[0])
                    self.assertEqual(painting.shape,(2048,2048,3))
                    self.assertEqual(tiles.B,1536)
                    self.assertEqual(tiles.top,1)
                    tiles.update()

    def test_spot_checks_do_not_compare_against_legacy_1024_paintings(self):
        source=(ROOT/'coordinator/src/index.ts').read_text(encoding='utf-8')
        sql=re.search(r'`(SELECT f.id, f.i, f.j, f.hint, f.embeds FROM frames f JOIN results r.*?ORDER BY RANDOM\(\) LIMIT 1)`',source,re.S).group(1)
        with closing(sqlite3.connect(':memory:')) as db:
            db.executescript('''
                CREATE TABLE frames(id TEXT, i INTEGER, j INTEGER, hint TEXT, embeds TEXT, status TEXT, accepted_result INTEGER);
                CREATE TABLE results(id INTEGER, volunteer_id INTEGER, pipeline TEXT, frame_id TEXT, kind TEXT);
                INSERT INTO frames VALUES ('legacy',0,0,NULL,NULL,'accepted',1),('current',1,0,NULL,NULL,'accepted',2);
            ''')
            db.executemany('INSERT INTO results VALUES (?,1,?,?,\'paint\')',[(1,pc.EMBEDS_PIPELINE,'legacy'),(2,pc.PIPELINE,'current')])
            self.assertEqual(db.execute(sql,(2,pc.PIPELINE)).fetchone()[0],'current')

    def test_standalone_export_keeps_the_new_resolution(self):
        with mock.patch.dict(os.environ,{'YATINYPRAGUE_ADMIN_TOKEN':'test-only'}):
            import export_map
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'map.png'
            frames=[{'id':'h0_f0_0','i':0,'j':0,'status':'accepted','r':1}]
            data=io.BytesIO();Image.new('RGB',(2048,2048),(80,120,160)).save(data,format='WEBP',lossless=True)
            def get(url,**kwargs):
                return mock.Mock(json=lambda:frames,content=data.getvalue())
            with mock.patch.object(export_map,'CACHE',Path(tmp)/'cache'), \
                    mock.patch.object(export_map.requests,'get',side_effect=get), \
                    mock.patch.object(sys,'argv',['export_map.py',str(out),'--as-painted']):
                export_map.main()
            with Image.open(out) as image:
                self.assertEqual(image.size,(2048,2048))


if __name__=='__main__':
    unittest.main()
