import os
import io
import base64
from PIL import Image

base = r'C:\Users\Asus\.gemini\antigravity\scratch\smart-farming-pakcoy-new'
out_dir = os.path.join(base, 'data', 'forecast_images')
os.makedirs(out_dir, exist_ok=True)

img_sources = [
    os.path.join(base, 'data', 'images', 'Masa_Pertumbuhan', 'Masa_Pertumbuhan_001.jpg'),
    os.path.join(base, 'data', 'images', 'Masa_Pertumbuhan', 'Masa_Pertumbuhan_014.jpg'),
    os.path.join(base, 'data', 'images', 'Mendekati_Panen', 'Mendekati_Panen_038.jpg'),
    os.path.join(base, 'data', 'images', 'Siap_Panen', 'Siap_Panen_073.jpg')
]

b64_dict = {}

for idx, p in enumerate(img_sources, 1):
    if os.path.exists(p):
        im = Image.open(p)
        im = im.convert('RGB')
        im.thumbnail((360, 240))
        
        # Save to disk
        out_path = os.path.join(out_dir, f'day_{idx}.jpg')
        im.save(out_path, format='JPEG', quality=80)
        
        # Buffer to base64
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=80)
        b64_str = base64.b64encode(buf.getvalue()).decode('utf-8')
        b64_dict[f'day_{idx}'] = f'data:image/jpeg;base64,{b64_str}'
        print(f'Day {idx} saved: {os.path.getsize(out_path)/1024:.1f} KB, b64 len: {len(b64_str)}')

# Write helper file
helper_path = os.path.join(base, 'data', 'forecast_b64.py')
with open(helper_path, 'w', encoding='utf-8') as f:
    f.write('FORECAST_BASE64_IMAGES = {\n')
    for k, v in b64_dict.items():
        f.write(f'    "{k}": "{v}",\n')
    f.write('}\n')

print('Helper written to:', helper_path)
