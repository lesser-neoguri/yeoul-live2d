// Cut in model space, preserving all registration offsets and transparent
// margins. Each boundary follows a lock, with a short underlap at the roots.
const {createCanvas,Path2D}=require('@napi-rs/canvas');
const fs=require('node:fs');
require('../web/hair.js');
const W=1024,H=1612;
const make=()=>createCanvas(W,H);
function cut(image,d,blur=0,grow=0){
  const a=make(),g=a.getContext('2d'),p=new Path2D(d);
  g.save();if(blur)g.filter='blur('+blur+'px)';
  g.fill(p);if(grow){g.lineWidth=grow*2;g.lineJoin='round';g.stroke(p)}
  g.restore();g.globalCompositeOperation='source-in';g.drawImage(image,0,0);
  return a;
}
const pin=[
 'M697 376 C688 366 694 352 703 352 C711 352 718 363 715 372 C723 359 740 361 738 374 C738 381 733 385 725 386 C742 388 742 406 729 409 Q722 410 715 401 C717 420 691 425 693 406 Q693 398 701 393 C686 400 671 388 680 379 Q686 373 697 376 Z',
 'M705 439 L763 412 Q770 411 769 419 L708 447 Q701 448 703 441Z'
].join(' ');
const curl='M374 151 C388 40 577 54 559 152 Q555 178 530 202 C548 162 543 139 527 120 Q480 64 420 109 Q395 124 388 155Z';
const forelock='M525 199 C560 214 556 272 524 315 C492 357 451 380 426 379 C381 381 349 356 359 296 Q355 355 402 360 C450 360 520 293 525 199Z';
// Broad coverage beneath the part. These locks stop well above the free
// ends of the bangs. Hiding a piece reveals the layer underneath.
const paths={
  crown:'M254 310 Q213 291 286 211 L365 105 L468 94 L672 110 Q778 208 782 314 Q747 292 694 346 C620 291 569 301 538 314 Q437 291 385 361 Q310 326 254 310Z',
  sideL:'M57 246 L244 198 Q315 165 398 172 C360 209 389 281 350 374 Q323 443 302 515 Q293 568 283 607 L295 729 L218 770 L53 758Z',
  sideR:'M631 151 Q730 157 840 256 L965 294 L959 770 L757 752 Q776 673 752 595 C731 497 718 385 670 295 Q654 243 631 151Z',
  lockL:'M265 595 C257 539 289 452 367 367 Q358 441 370 470 Q314 579 385 587 L436 605 L446 716 L313 713 Q265 673 265 595Z',
  lockR:'M679 380 Q744 417 758 496 Q766 566 762 597 Q767 670 705 696 L610 702 L593 607 Q676 564 679 514 Q701 468 679 380Z',
  fringeL:'M522 201 C461 163 373 243 317 314 Q303 359 263 415 Q284 423 312 391 Q275 437 248 456 Q280 514 356 474 Q353 502 348 532 L382 560 L432 494 Q472 429 472 394 C484 302 514 253 522 201Z',
  fringeC:'M524 198 Q563 192 592 289 L597 364 L591 540 L524 563 L404 560 L409 523 Q447 490 466 388 Q469 306 505 244Z',
  fringeR:'M531 207 Q567 177 593 198 Q682 247 734 339 C764 398 796 430 826 454 Q775 447 745 427 Q745 506 709 563 C704 494 666 497 636 455 Q601 420 593 354 Q576 263 531 207Z'
};
// Continue the painted texture underneath pieces that can be removed.
// Use a second area of the same lock along its length. The root above
// the forehead and the pin have their own donor areas in the drawing.
function beneath(g,image,d,dx,dy,blur=1.5,grow=2){
  const sample=make(),s=sample.getContext('2d');
  s.drawImage(image,dx,dy);
  g.save();g.globalCompositeOperation='source-atop';
  g.drawImage(cut(sample,d,blur,grow),0,0);g.restore();
}
module.exports=function separate(layers){
  const hair=layers.head, plate=make(),g=plate.getContext('2d');
  g.drawImage(hair,0,0);
  layers.pin=cut(hair,pin,.52,1.05);
  layers.curl=cut(hair,curl,.5,.3);
  layers.forelock=cut(hair,forelock,.75,.35);
  // The tip of the cowlick lifts clear of both sides of the crown.
  g.save();g.globalCompositeOperation='destination-out';
  g.fill(new Path2D('M342 60 H610 V128 Q552 143 540 140 C485 112 438 124 375 161 L342 172Z'));
  g.restore();
  beneath(g,hair,'M530 132 Q548 170 527 195 Q560 182 558 133Z',-34,3,1.4,1.4);
  beneath(g,hair,pin.split(' M705')[0],31,84,3.6,7);
  beneath(g,plate,'M705'+pin.split(' M705')[1],-9,-35,3.6,7);
  // Reconstruct the hair under the wave from two directions, following
  // the falling strands. Keep the upper knot clear of the dark part line.
  beneath(g,hair,'M350 320 Q393 353 428 332 Q467 320 493 292 L513 337 Q439 405 365 371Z',-17,74,5,4);
  beneath(g,hair,'M516 222 Q561 235 537 304 L509 333 L486 299Z',59,-18,4,3);
  for(const [key,path] of Object.entries(paths))layers[key]=cut(plate,path,.58,.42);
  for(const name of YeHair.front){
    fs.writeFileSync('layers/'+name+'.png',layers[name].toBuffer('image/png'));
  }
  const all=make(),a=all.getContext('2d');
  for(const name of YeHair.front)a.drawImage(layers[name],0,0);
  const missing=make(),m=missing.getContext('2d');
  m.drawImage(hair,0,0);m.globalCompositeOperation='destination-out';m.drawImage(all,0,0);
  fs.writeFileSync(require('node:os').tmpdir()+'/ye5-missing.png',missing.toBuffer('image/png'));
  fs.writeFileSync(require('node:os').tmpdir()+'/ye5-assembled.png',all.toBuffer('image/png'));
};
