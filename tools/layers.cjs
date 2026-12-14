// Register the original artwork in a 1024 x 1612 model space. The rig stores
// geometry in source-image pixels. The extra 76px at the top allow ear motion.
const {createCanvas,loadImage,Path2D}=require('@napi-rs/canvas');
const fs=require('node:fs');
const W=1024,H=1612,make=()=>createCanvas(W,H);
const layers={};
const p=d=>new Path2D(d);
let original;
function paint(name,fn){
  const canvas=layers[name]=make(),c=canvas.getContext('2d');
  c.translate(0,76);fn(c);
  fs.writeFileSync('layers/'+name+'.png',canvas.toBuffer('image/png'));
}
function cut(c,d,img=original){
  c.save();c.clip(p(d));c.drawImage(img,0,0);c.restore();
}
function fill(c,d,color){c.fillStyle=color;c.fill(p(d))}
function line(c,d,col,w){c.strokeStyle=col;c.lineWidth=w;c.stroke(p(d))}
function grad(c,x,y,a,b,colors){
  const g=c.createLinearGradient(x,y,a,b);
  colors.forEach((v,i)=>g.addColorStop(i/(colors.length-1),v));return g;
}
function soft(c,x,y,w,h,colors){
  c.save();c.translate(x,y);c.scale(w,h);
  const g=c.createRadialGradient(0,0,0,0,0,1);colors.forEach((v,i)=>g.addColorStop(i/(colors.length-1),v));c.fillStyle=g;c.fillRect(-1,-1,2,2);c.restore();
}
function veil(c,d,col,s=2){
  c.save();c.shadowBlur=s;c.shadowColor=typeof col==='string'?col:'#ffead5';fill(c,d,col);c.restore();
}
const earCuts=[
 'M160 203 L245 239 Q293 176 386 102 L364 59 L250 -2 L119 -2Z',
 'M646 93 Q740 152 787 245 L891 190 L860 -2 L678 -2Z'
];
const skull='M0 0 H1024 V733 H619 L618 654 Q563 696 538 698 Q533 700 523 695 Q469 670 451 663 L452 731 H0Z';
const eyes=[
 {side:'L',x:417,y:478,
   white:'M356 484 C379 464 397 454 416 455 Q443 456 466 473 Q472 483 463 493 C431 493 412 507 386 507 Q362 505 356 484Z',
   top:'M322 480 Q338 479 346 470 L336 467 L349 465 L334 453 L357 456 Q366 448 378 448 L370 435 L391 443 L390 435 L414 442 L417 437 L425 443 Q453 448 469 476 Q428 453 414 456 Q390 456 360 485 L371 498 Q352 493 349 488 L329 488Z',
   bottom:'M353 490 Q371 511 396 506 C420 502 446 492 465 493 L462 498 L437 506 L393 519 L363 510Z',
   iris:'M384 468 Q393 456 411 456 Q433 455 447 467 Q457 480 449 494 Q418 502 400 504 Q380 491 384 468Z',
   brow:'M359 400 Q417 365 450 379 L460 389 Q424 379 359 406Z',
   base:'M330 483 Q350 477 354 462 Q379 440 401 441 Q443 443 462 470 L466 482 L452 493 L390 511 Q359 506 347 488Z',
   rim:'M365 452 Q391 425 430 435 T459 449',angle:-.104},
 {side:'R',x:625,y:459,
   white:'M575 462 Q604 431 637 436 Q660 437 684 456 C682 481 666 486 646 484 Q604 480 584 483 Q575 474 575 462Z',
   top:'M569 464 Q579 440 607 430 L600 424 L617 426 L640 414 L639 423 L660 409 L656 423 L683 416 L677 425 L700 424 L689 434 Q698 450 721 447 L694 461 L671 478 L680 456 Q625 414 569 464Z',
   bottom:'M582 485 Q600 479 644 483 Q670 486 685 462 L696 468 L685 482 L658 498 L594 492Z',
   iris:'M596 448 Q614 433 640 438 L654 443 Q665 466 649 483 Q620 480 602 481 Q586 469 596 448Z',
   brow:'M558 375 Q584 348 642 363 L689 388 Q615 355 558 378Z',
   base:'M575 458 Q589 421 642 422 Q680 422 699 448 L711 450 L685 464 Q674 489 641 488 L588 484Z',
   rim:'M571 444 Q603 389 664 420',angle:.075}
];
// Soft alpha falloff paints the hidden lid surface without box edges.
function feather(c,d,paint,radius=3,edge=1.4){
  c.save();c.filter='blur('+radius+'px)';c.lineWidth=2*edge;c.lineJoin='round';
  c.strokeStyle=paint;c.fillStyle=paint;
  const q=p(d);c.stroke(q);c.fill(q);c.restore();
}
function detail(c,d,s=1,expand=0) {
  if (!s) return cut(c,d);
  const plate=make(),m=plate.getContext('2d');
  feather(m,d,'#000',s,expand);
  m.globalCompositeOperation='source-in';m.drawImage(original,0,0);c.drawImage(plate,0,0);
}
function buildHead(){
  // Extend the roots *under* the hairline on both ear pieces.
  for (const [i,d] of earCuts.entries()){
    paint('ear'+'LR'[i],c=>{
      c.save();c.translate(i? -19:19,28);
      cut(c,d);c.restore();
      cut(c,d);
    });
  }
  paint('body',c=>{
    cut(c,'M0 738 L445 728 L455 722 L612 722 L630 731 L1024 737 L1024 1536 H0Z');
    // Continuous skin under the moving jaw, with the knitted front rim
    // left intact. Its light paper grain is independent of the cast shadow.
    const neck='M447 599 L620 599 Q617 665 616 714 Q615 740 619 755 Q546 782 452 753 Q458 727 452 683Z';
    c.save();c.clip(p(neck));
    c.fillStyle=grad(c,0,604,0,769,['#bc7054','#e5a17d','#f9c19e','#ffd3b4','#ffdbc3']);
    c.fillRect(445,596,180,182);
    soft(c,459,695,76,154,['#be554348','#c3554033','#c8734f00']);
    soft(c,602,738,92,86,['#fff7e448','#ffecd51b','#ffe1c100']);
    line(c,'M447 599 L452 683 Q458 727 452 753 M620 599 Q617 665 616 714 Q615 740 619 755','#a4573c',3.5);
    let seed=57301;
    for(let j=0;j<15500;j++){
      seed=(Math.imul(1664525,seed)+1013904223)>>>0;
      c.fillStyle=seed&1?'#fff4dc1c':'#9232190d';
      c.fillRect(445+((seed>>>20)&4095)*.044,603+((seed>>>7)&4095)*.042,1.3,1.3);
    }
    c.restore();
  });
  // Paths below use the same registered coordinates as the model. The back
  // of the bob passes behind the neck, even when the chin lifts and turns.
  const register=(name,fn)=>paint(name,c=>{c.translate(0,-76);fn(c)});
  const crop=(c,d)=>{c.save();c.clip(p(d));c.drawImage(original,0,76);c.restore()};
  register('nape',c=>{
    // Pull the dark painted underside of the bob round the back of the
    // head. The roots sit under the front locks, the tips retain their alpha.

    const backing='M253 573 Q245 490 317 495 Q474 523 740 500 Q806 495 806 576 Q767 643 710 688 Q668 762 587 790 Q609 787 623 760 Q546 796 442 767 Q462 779 470 780 Q388 767 312 692 Z';
    c.save();c.clip(p(backing));
    fill(c,backing,grad(c,0,566,0,778,['#823e39','#804039','#9c5348','#b06b58']));
    c.globalAlpha=.73;
    for(let i=0;i<8;i++){
      c.save();c.translate(275+75*i,555);c.rotate((3.5-i)*.082);
      c.drawImage(original,319,603,58,70,-52,-81,166,314);c.restore();
    }
    c.globalAlpha=1;soft(c,525,640,228,168,['#692e30c9','#77322eb4','#812f2e00']);
    c.restore();
    // Two inward-facing curls extend under the neck and hide the seam.
    function lock(d,dx){
      const lock=make(),g=lock.getContext('2d');
      crop(g,d);g.globalCompositeOperation='destination-in';
      g.fillStyle=grad(g,0,637,0,746,['#0000','#0005','#000d','#000']);
      g.fillRect(210,615,619,195);
      c.save();c.globalAlpha=.77;c.drawImage(lock,dx,0);c.restore();
    }
    {
      const offset=64;
      lock('M266 628 C298 726 362 827 444 785 Q400 798 378 726 L361 669 L332 646Z',offset);
      lock('M653 714 Q625 782 618 779 Q648 773 687 740 Q648 804 620 789 Q659 807 702 764 Q748 719 734 616Z',-offset);
    }
    crop(c,'M170 635 L252 535 L303 559 L332 622 L355 648 L362 672 L379 688 L395 710 L427 731 L450 742 Q448 767 427 782 Q447 781 451 771 L451 810 H170Z');
    crop(c,'M618 810 V778 Q644 760 629 753 Q617 749 618 734 L647 712 L669 685 L686 648 L697 613 L735 551 L853 607 L852 810Z');
    // These two small flyaways belong to the front layer only. They
    // would detach from their strands if duplicated on the moving nape.
    c.clearRect(155,719,53,54);c.clearRect(820,687,49,44);
    c.clearRect(403,804,252,14);
    c.save();c.globalCompositeOperation='destination-out';
    fill(c,'M147 621 Q174 631 186 659 Q191 698 213 710 L210 733 H147Z','#000');
    c.globalCompositeOperation='source-atop';
    soft(c,522,649,226,152,['#61252560','#67272948','#813f3500']);
    c.restore();
  });
  // This outline continues beneath the fringe. Only the exposed part of
  // the pointed chin uses the original silhouette at neutral yaw.
  register('jaw',c=>{
    const contour='M298 477 C306 334 377 284 515 277 C659 270 756 348 752 481 Q753 548 716 600 C689 637 687 666 657 695 C634 718 594 747 557 766 Q539 777 526 771 C465 744 420 731 388 689 C370 663 358 627 332 601 Q297 558 298 477 Z';
    const base=grad(c,300,566,747,528,['#c3715a','#fcba99','#ffdbbf','#ffe0c8','#ffe2ce','#ffe0cc','#ffd5b7','#fcb693','#be6f5c']);
    fill(c,contour,base);
    c.save();c.clip(p(contour));
    soft(c,531,698,184,169,['#ffe4d4','#ffe6d4e6','#ffe7d800']);
    soft(c,540,600,77,190,['#ffebd8','#ffe8d89a','#ffe2d100']);
    soft(c,502,466,187,113,['#e49272a9','#eea5856e','#ffb89900']);
    soft(c,438,588,116,83,['#ff986c78','#ffad805a','#ffba8800']);
    soft(c,618,573,112,92,['#ff926478','#ffab825a','#ffb38300']);
    // The paper tooth is fixed to the jaw so it never swims between frames.
    let seed=1943;
    for(let j=0;j<62000;j++){
      seed=(Math.imul(1664525,seed)+1013904223)>>>0;
      c.fillStyle=seed&1?'#fffdec25':'#983b150c';
      c.fillRect(300+((seed>>>20)&4095)*.111,360+((seed>>>7)&4095)*.102,1.3,1.3);
    }
    line(c,contour,'#e79c7270',6);
    c.restore();line(c,contour,'#9e533b',2.1);
  });
  // Project the underside of the jaw onto the neck. A tight contact edge
  // sits inside a warmer penumbra, both clipped by the body in the rig.
  register('shadow',c=>{
    const edge='M300 600 L726 600 Q685 674 657 695 C634 718 594 747 557 766 Q539 777 526 771 C465 744 420 731 388 689 Q355 644 300 600Z';
    for(const [down,blur,color] of [[29,14,'#af513d4a'],[15,5,'#9e483438'],[5,2,'#8d392b2c']]){
      c.save();c.translate(0,down);
      feather(c,edge,color,blur,0);c.restore();
    }
  });
  // Hatching and the fine highlights live on the cheekbones. Retain them
  // from the painting without baking the lashes, nose or tendrils into skin.
  register('cheeks',c=>{
    for(const [x,y,w,h,k] of [[412,616,68,34,-.13],[637,595,63,33,-.02]]){
      c.save();c.translate(x,y);c.rotate(k);
      soft(c,0,0,w*1.34,h*1.38,['#ff906a68','#ffa08065','#ff9e7100']);
      c.restore();
    }
    const marks=make(),g=marks.getContext('2d');
    feather(g,'M366 608 Q397 598 437 588 L472 580 L473 634 L413 654 L397 641 L374 628Z','#fff',5,0);
    feather(g,'M572 570 Q620 566 670 573 L687 562 L669 602 L640 621 L586 624Z','#fff',5,0);
    g.globalCompositeOperation='source-in';g.drawImage(original,0,76);c.drawImage(marks,0,0);
    for(const [x,y] of [[405,541],[632,518]]){
      soft(c,x,y,81,52,['#c6774e57','#cd704b42','#e78b5e00']);
    }
    line(c,'M366 533 Q407 493 455 523 M575 516 Q614 470 675 502','#be704d88',1.7);
  });
  register('head',c=>{
    // Follow the individual arcs of the locks across the forehead and
    // the curved tips in front of the jaw. The skin is a real opening.
    const opening=[
      'M162 820 Q239 728 269 609',
      'C277 660 338 691 385 691 Q411 690 419 672 Q412 688 390 681 C354 674 322 645 318 604',
      'Q357 657 411 644 Q350 652 327 569 Q342 609 371 599 Q340 604 331 521',
      'L337 531 Q343 506 354 491 L374 479 Q389 464 399 442',
      'Q381 505 349 529 Q402 495 413 446 Q405 490 373 515',
      'Q429 503 471 391 Q462 483 426 517 Q473 492 500 468',
      'Q493 519 464 542 Q522 531 559 424 Q547 501 495 538',
      'Q544 519 568 366 C571 449 553 545 510 541 Q584 560 598 365',
      'Q638 434 666 466 Q677 488 702 505',
      'Q671 479 657 451 Q670 488 701 506',
      'C704 553 693 602 661 621 Q641 632 630 625 Q647 640 686 613',
      'Q704 598 716 582 Q695 662 659 670 Q640 676 629 660',
      'Q636 690 704 671 Q745 660 762 597 Q779 721 878 820Z'
    ].join(' ');
    c.save();c.translate(0,76);
    cut(c,skull);
    c.globalCompositeOperation='destination-out';
    for(const d of earCuts)fill(c,d,'#000');
    c.restore();
    // Continue each strand's own grain through the tiny areas originally
    // covered by brows and the ends of the lashes.
    function mend(d,dx,dy,r=2){
      const patch=make(),g=patch.getContext('2d');feather(g,d,'#000',r,2);
      g.globalCompositeOperation='source-in';g.drawImage(original,dx,76+dy);
      c.save();c.globalCompositeOperation='source-atop';c.drawImage(patch,0,0);c.restore();
    }
    mend('M663 659 L680 624 L706 593 L687 646 L665 667Z',-15,0,1.6);
    mend('M316 553 L336 551 L337 567 L316 568 Z',5,21);
    mend('M699 515 L725 520 L722 531 L698 540Z',-3,21);
    mend('M349 480 Q400 447 454 452 L459 463 Q403 452 355 488Z',-9,21,2.4);
    mend('M556 451 Q586 419 654 434 L691 459 L677 466 L635 446 L571 458Z',-4,22);
    mend('M645 438 Q684 447 690 467 L670 463 L653 455Z',14,22);
    c.save();c.globalCompositeOperation='destination-out';fill(c,opening,'#000');c.restore();
    const cast=make(),shade=cast.getContext('2d');
    shade.drawImage(layers.head,0,0);shade.globalCompositeOperation='source-in';
    shade.fillStyle='#ae4b2b49';shade.fillRect(278,331,474,348);
    c.save();c.globalCompositeOperation='destination-over';
    c.filter='blur(4px)';c.drawImage(cast,0,6);c.restore();
  });
}
function buildEye(e){
  const {x,y,side:k}=e;
  paint('brow'+k,c=>{
    const shape=k==='L'?'M358 406 Q413 363 457 385 C431 379 399 384 358 406 Z':'M555 380 C586 343 653 361 688 390 C644 365 587 361 555 380Z';
    fill(c,shape,'#a05a4090');line(c,shape,'#96533975',.8);
    line(c,k==='L'?'M378 394 Q426 368 452 383':'M567 371 Q600 351 655 372','#fbd7ac99',1.15);
  });
  paint('white'+k,c=>{
    fill(c,e.white,grad(c,x,y-24,x,y+28,['#976056','#dcafa1','#f7e0d7','#fff6ed']));
    c.save();c.clip(p(e.white));
    soft(c,x+(k==='L'?-54:54),y-4,44,28,['#ab6652a0','#a9766000']);c.restore();
  });
  paint('iris'+k,c=>{
    c.fillStyle=grad(c,x,y-34,x,y+33,['#261922','#334344','#658782','#8cbdab','#eae198']);
    c.beginPath();c.ellipse(x,y,34.1,35,0,0,2*Math.PI);c.fill();
    cut(c,e.iris);
  });
  paint('lash'+k,c=>{
    detail(c,e.top,1.3,.8);detail(c,e.bottom,1,1);
  });
  paint('blink'+k,c=>{
    c.translate(x+(k==='L'?-6:2),y+6);c.rotate(e.angle);
    if(k==='R')c.scale(-1,1);
    const ink=grad(c,-63,8,45,2,['#763826','#512a22','#5f281a','#a65334']);
    fill(c,'M-66 5 C-53 13 -50 8 -39 3 Q0 -19 52 5 Q-1 -9 -40 13 Q-55 21 -66 5Z',ink);
    fill(c,'M-51 11 Q-60 10 -64 2 Q-56 6 -44 6 M-44 8 Q-58 7 -57 -1 Q-55 3 -38 6 M-42 10 Q-56 18 -60 13 Q-56 22 -37 12 M-39 6 Q-47 6 -47 0 Q-40 5 -33 4 M-24 2 Q-35 2 -36 -5 Q-30 1 -20 -2 M-21 0 Q-24 0 -27 -6 Q-21 -3 -15 -3',ink);
    fill(c,'M-48 11 Q-30 -2 12 -3 Q-30 -6 -48 11Z','#c474505c');
    line(c,'M-37 -7 Q-3 -23 29 -9','#d9835fb0',1.35);
    line(c,'M-40 13 Q-31 7 -22 6','#894126',1.2);
  });
}
function buildLips(){
  paint('nose',c=>detail(c,'M522 526 Q532 513 535 539 L528 559 L523 554Z',2,2));
  paint('blush',c=>{
    for(const [x,y] of [[410,541],[640,519]])soft(c,x,y,68,41,['#ff51536b','#ff70724c','#ff604600']);
  });
  paint('mouth',c=>detail(c,'M483 598 L578 590 Q585 591 578 601 L540 615 H512 L482 605Z',3,2));
  paint('mouthOpen',c=>{
    c.translate(533,600);c.rotate(-.076);
    const d='M-44 -5 Q-31 0 -7 -1 Q-5 -1 0 0 Q13 -3 42 -6 C33 14 24 28 0 29 Q-26 29 -44 -5Z';
    fill(c,d,grad(c,0,-5,0,26,['#5e271d','#a03e31','#e87364']));
    c.save();c.clip(p(d));
    soft(c,-1,32,34,21,['#ffc1a2','#fe9580','#ff857300']);
    fill(c,'M-31 17 Q-12 8 1 13 Q22 10 30 23 L20 40 L-31 29Z','#ff9584');
    line(c,'M-16 16 Q-11 14 -5 15','#ffbaa0',2);
    fill(c,'M-44 -8 L43 -9 L43 -6 Q-2 11 -44 -5Z','#fff2de');
    fill(c,'M-31 -2 L-25 7 L-20 0Z','#fff4db');
    c.restore();line(c,d,'#974832',1.8);
    soft(c,0,35,24,7,['#e97e6b55','#eb887700']);
    line(c,'M-6 34 Q1 35 6 34','#fff4e6',2);
  });
}
(async()=>{
  original=await loadImage('art/yeoul.png');
  buildHead();require('./hair.cjs')(layers);eyes.forEach(buildEye);buildLips();
  for(const k of ['L','R']){
    paint('eye'+k,c=>{
      c.translate(0,-76);c.drawImage(layers['white'+k],0,0);c.globalCompositeOperation='source-atop';c.drawImage(layers['iris'+k],0,0);
      c.globalCompositeOperation='source-over';c.drawImage(layers['lash'+k],0,0);
    });
  }
  for (const open of [true,false]) {
    const out=make(),c=out.getContext('2d');
    c.fillStyle='#fff2e8';c.fillRect(0,0,W,H);
    const torso=make(),t=torso.getContext('2d');
    t.drawImage(layers.body,0,0);t.globalCompositeOperation='source-atop';t.drawImage(layers.shadow,0,0);
    for(const k of ['nape','body','earL','earR','jaw','cheeks','browL','browR','nose',...(open?['eyeL','eyeR','mouth']:['blinkL','blinkR','mouthOpen']),...YeHair.front])c.drawImage(k==='body'?torso:layers[k],0,0);
    fs.writeFileSync(require('node:os').tmpdir()+'/ye-'+(open?'open':'smile')+'.png',out.toBuffer('image/png'));
  }
})();
