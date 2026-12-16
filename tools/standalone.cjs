// Build a shareable, offline HTML preview. No network fetches, including on file://.
const fs=require('node:fs');
const text=path=>fs.readFileSync(path,'utf8');
let html=text('index.html').replace('<link rel="stylesheet" href="web/studio.css">',()=>'<style>'+text('web/studio.css')+'</style>');
// The portable offline viewer has no local inference server.
html=html.replace(/<a id="createAvatar".*?<\/a>/,'');
html=html.replace(/<img src="(art\/mood[0-4]\.png)"/g,(_,src)=>'<img src="data:image/png;base64,'+fs.readFileSync(src).toString('base64')+'"');
html=html.replace(/<script src="([^"]*)"><\/script>/g,(_,src)=>{
 let code=text(src);
 if(src==='web/tracking.js'){
   const raw=text('tracking/landmarker.js');
   code=code.replace(/function loadAssets\(\) \{[\s\S]*?\n  \}/,()=>[
     'function loadAssets(){',
     ' if (!assets){',raw,
     '   assets=Promise.resolve(window.YeLandmarkerData);delete window.YeLandmarkerData;',
     ' } return assets;',
     '}'
   ].join('\n'));
 }
 return '<script>\n'+code.replace(/<\/script/gi,'<\\/script')+'\n</script>';
});
const notes=[text('tracking/ATTRIBUTION.md'),text('tracking/LICENSE'),text('tracking/NOTICE')].join('\n');
html=html.replace('</body>',()=>'<script type="text/plain" id="third-party-notices">'+notes.replace(/<\/script/gi,'<\\/script')+'</script>\n</body>');
for(const m of html.matchAll(/<script>([\s\S]*?)<\/script>/g))new Function(m[1]);
fs.writeFileSync('Yeoul.html',html);
