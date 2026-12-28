import * as THREE from 'https://esm.sh/three@0.170.0';
import { RoomEnvironment } from 'https://esm.sh/three@0.170.0/examples/jsm/environments/RoomEnvironment.js';

(function initLolo3D() {
    const container = document.getElementById('lolo-3d-hero');
    if (!container) return;

    function mountFallback() {
        if (container.querySelector('img')) return;
        container.innerHTML = '';
        const img = document.createElement('img');
        img.src = 'assets/lolo-icon.png';
        img.alt = 'Lolo';
        img.className = 'welcome-avatar-fallback';
        container.appendChild(img);
    }

    let renderer;
    const canvas = document.createElement('canvas');
    canvas.className = 'lolo-3d-canvas';
    canvas.setAttribute('aria-label', 'Lolo 3D interactive mascot');

    try {
        renderer = new THREE.WebGLRenderer({
            canvas,
            alpha: true,
            antialias: true,
            powerPreference: 'high-performance'
        });
    } catch (_) {
        mountFallback();
        return;
    }

    container.innerHTML = '';
    container.appendChild(canvas);

    const SIZE = 168;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(SIZE, SIZE, false);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.25;

    // Scene & Camera (exact match to E:\portfolio\lolo3d.js)
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 50);
    camera.position.set(0, 0, 5.2);

    // Studio Chrome Environment
    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const envTexture = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTexture;

    // Warm gold + cool sky rim lights for liquid silver chrome reflections
    const ambient = new THREE.AmbientLight(0xffffff, 0.6);
    scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
    keyLight.position.set(-2.5, 3.5, 4);
    scene.add(keyLight);

    const warmRim = new THREE.DirectionalLight(0xffcf87, 2.4);
    warmRim.position.set(3.2, -2.2, 2.0);
    scene.add(warmRim);

    const coolRim = new THREE.DirectionalLight(0x9ecbff, 1.8);
    coolRim.position.set(-3.2, 1.8, -1.5);
    scene.add(coolRim);

    const botGroup = new THREE.Group();
    scene.add(botGroup);

    // 1. Puffy Rounded 5-Point Star Shape
    function createRoundedStarShape(outerR = 1.12, innerR = 0.64, points = 5) {
        const shape = new THREE.Shape();
        const step = (Math.PI * 2) / points;
        const startAngle = Math.PI / 2;

        const vertices = [];
        for (let i = 0; i < points; i++) {
            const outerAngle = startAngle + i * step;
            const innerAngle = outerAngle + step / 2;
            vertices.push({
                x: Math.cos(outerAngle) * outerR,
                y: Math.sin(outerAngle) * outerR,
                type: 'outer'
            });
            vertices.push({
                x: Math.cos(innerAngle) * innerR,
                y: Math.sin(innerAngle) * innerR,
                type: 'inner'
            });
        }

        const n = vertices.length;
        const mid0 = {
            x: (vertices[n - 1].x + vertices[0].x) * 0.5,
            y: (vertices[n - 1].y + vertices[0].y) * 0.5
        };
        shape.moveTo(mid0.x, mid0.y);

        for (let i = 0; i < n; i++) {
            const curr = vertices[i];
            const next = vertices[(i + 1) % n];
            const mid = {
                x: (curr.x + next.x) * 0.5,
                y: (curr.y + next.y) * 0.5
            };
            shape.quadraticCurveTo(curr.x, curr.y, mid.x, mid.y);
        }

        return shape;
    }

    const starShape = createRoundedStarShape(1.16, 0.68, 5);
    const starGeo = new THREE.ExtrudeGeometry(starShape, {
        depth: 0.22,
        bevelEnabled: true,
        bevelThickness: 0.24,
        bevelSize: 0.19,
        bevelOffset: 0,
        bevelSegments: 24,
        curveSegments: 32
    });
    starGeo.center();
    starGeo.computeBoundingBox();
    const frontZ = starGeo.boundingBox.max.z;

    const chromeMat = new THREE.MeshPhysicalMaterial({
        color: 0xeef3f8,
        metalness: 1.0,
        roughness: 0.055,
        clearcoat: 1.0,
        clearcoatRoughness: 0.03,
        envMapIntensity: 1.75
    });

    const starMesh = new THREE.Mesh(starGeo, chromeMat);
    botGroup.add(starMesh);

    // 2. Thin Silver Chrome Bezel Ring
    const bezelGeo = new THREE.TorusGeometry(0.49, 0.034, 24, 64);
    const bezelMesh = new THREE.Mesh(bezelGeo, chromeMat);
    bezelMesh.position.set(0, -0.02, frontZ + 0.006);
    botGroup.add(bezelMesh);

    // 3. Obsidian Black Circular Face with Animated Orange LED Expressions
    const faceCanvas = document.createElement('canvas');
    faceCanvas.width = 512;
    faceCanvas.height = 512;
    const fctx = faceCanvas.getContext('2d');

    const faceTexture = new THREE.CanvasTexture(faceCanvas);
    faceTexture.colorSpace = THREE.SRGBColorSpace;
    faceTexture.anisotropy = 4;

    const faceGeo = new THREE.CircleGeometry(0.48, 64);
    const faceMat = new THREE.MeshBasicMaterial({
        map: faceTexture,
        toneMapped: false
    });
    const faceMesh = new THREE.Mesh(faceGeo, faceMat);
    faceMesh.position.set(0, -0.02, frontZ + 0.008);
    botGroup.add(faceMesh);

    // 4. Glossy Glass Dome Sheen over the Obsidian Face
    const glassGeo = new THREE.SphereGeometry(0.475, 32, 24, 0, Math.PI * 2, 0, Math.PI * 0.35);
    const glassMat = new THREE.MeshPhysicalMaterial({
        color: 0x05070b,
        transparent: true,
        opacity: 0.12,
        depthWrite: false,
        metalness: 0.05,
        roughness: 0.03,
        clearcoat: 1.0,
        clearcoatRoughness: 0.02,
        envMapIntensity: 1.6
    });
    const glassDome = new THREE.Mesh(glassGeo, glassMat);
    glassDome.rotation.x = Math.PI / 2;
    glassDome.scale.set(1, 0.25, 1);
    glassDome.position.set(0, -0.02, frontZ + 0.01);
    botGroup.add(glassDome);

    // Expression State: 'round' | 'happy' | 'wink' | 'blush' | 'sparkle' | 'love' | 'curious' | 'sleepy'
    let targetMouseX = 0;
    let targetMouseY = 0;
    let currentLookX = 0;
    let currentLookY = 0;
    let isHovered = false;
    let isPointerDown = false;
    let isPetting = false;
    let petDistance = 0;
    let lastPetX = 0;
    let lastPetY = 0;
    let lastTapTime = 0;
    let tapCount = 0;
    let tapCycleIdx = 0;
    let longPressTimer = null;
    let didLongPress = false;
    let lastInteractionTime = performance.now();

    let blinkAmount = 0;
    let nextBlinkTime = performance.now() + 2600;
    let blinkState = 'open';
    let forcedMood = null;
    let moodTimer = null;
    let autoMood = null;
    let autoMoodUntil = 0;
    let nextAutoMoodTime = performance.now() + 7000;

    // Lively spring physics for bounce, squish, tilt & spin
    let hopY = 0;
    let hopVel = 0;
    let squash = 0;      // positive = wider & shorter, negative = taller & narrower
    let squashVel = 0;
    let spinAngle = 0;
    let spinVel = 0;
    let wiggleAmp = 0;
    let extraTiltZ = 0;

    function triggerBounce(hopStrength = 2.6, squishStrength = 3.2) {
        hopVel = Math.max(hopVel, hopStrength);
        squashVel = Math.min(squashVel, -squishStrength);
    }

    function triggerSpin() {
        spinVel = Math.PI * 3.8;
        triggerBounce(3.2, 4.0);
    }

    function setMood(mood, durationMs = 0) {
        if (moodTimer) {
            clearTimeout(moodTimer);
            moodTimer = null;
        }
        forcedMood = mood;
        if (mood === 'sparkle' || mood === 'happy') {
            triggerBounce(2.2, 2.8);
        } else if (mood === 'love') {
            wiggleAmp = 0.14;
        } else if (mood === 'blush') {
            wiggleAmp = 0.08;
        }
        if (durationMs > 0) {
            moodTimer = setTimeout(() => {
                if (forcedMood === mood) {
                    forcedMood = null;
                }
                moodTimer = null;
            }, durationMs);
        }
    }

    window.setLoloMood = setMood;

    function drawCheeks(cx, cy, ox, oy, intensity = 1.0) {
        fctx.save();
        fctx.globalAlpha = 0.52 * intensity;
        const leftG = fctx.createRadialGradient(cx - 134 + ox * 0.85, cy + 48 + oy * 0.8, 4, cx - 134 + ox * 0.85, cy + 48 + oy * 0.8, 36);
        leftG.addColorStop(0, '#ff6b4a');
        leftG.addColorStop(1, 'rgba(255, 80, 40, 0)');
        fctx.fillStyle = leftG;
        fctx.beginPath();
        fctx.ellipse(cx - 134 + ox * 0.85, cy + 48 + oy * 0.8, 38, 22, 0, 0, Math.PI * 2);
        fctx.fill();

        const rightG = fctx.createRadialGradient(cx + 134 + ox * 0.85, cy + 48 + oy * 0.8, 4, cx + 134 + ox * 0.85, cy + 48 + oy * 0.8, 36);
        rightG.addColorStop(0, '#ff6b4a');
        rightG.addColorStop(1, 'rgba(255, 80, 40, 0)');
        fctx.fillStyle = rightG;
        fctx.beginPath();
        fctx.ellipse(cx + 134 + ox * 0.85, cy + 48 + oy * 0.8, 38, 22, 0, 0, Math.PI * 2);
        fctx.fill();
        fctx.restore();
    }

    function drawRoundEye(ex, ey, eyeScaleY, lookX, lookY, hovered, sizeScale = 1.0) {
        fctx.save();
        fctx.translate(ex, ey);
        fctx.scale(sizeScale * (hovered ? 1.06 : 1.0), eyeScaleY * sizeScale * (hovered ? 1.06 : 1.0));

        fctx.shadowColor = '#ff7b00';
        fctx.shadowBlur = hovered ? 30 : 22;

        const grad = fctx.createRadialGradient(0, -10, 6, 0, 0, 52);
        grad.addColorStop(0, '#ffd15c');
        grad.addColorStop(0.55, '#ff8800');
        grad.addColorStop(1, '#ff4d00');

        fctx.beginPath();
        fctx.arc(0, 0, 46, 0, Math.PI * 2);
        fctx.fillStyle = grad;
        fctx.fill();

        if (eyeScaleY > 0.32) {
            fctx.shadowBlur = 0;
            const px = lookX * 13;
            const py = -lookY * 10;

            fctx.beginPath();
            fctx.arc(px, py, 19, 0, Math.PI * 2);
            fctx.fillStyle = '#180900';
            fctx.fill();

            fctx.beginPath();
            fctx.arc(px - 7, py - 8, 6.5, 0, Math.PI * 2);
            fctx.fillStyle = 'rgba(255, 245, 210, 0.9)';
            fctx.fill();
        }
        fctx.restore();
    }

    function drawArchEye(ex, ey, eyeScaleY, hovered, flip = false) {
        fctx.save();
        fctx.translate(ex, ey);
        fctx.scale(hovered ? 1.08 : 1.0, (flip ? -1 : 1) * eyeScaleY * (hovered ? 1.08 : 1.0));

        fctx.shadowColor = '#ff7b00';
        fctx.shadowBlur = hovered ? 30 : 22;

        const grad = fctx.createLinearGradient(0, -52, 0, 36);
        grad.addColorStop(0, '#ffcc33');
        grad.addColorStop(0.5, '#ff8800');
        grad.addColorStop(1, '#ff5500');

        fctx.beginPath();
        fctx.arc(0, 12, 52, Math.PI * 1.06, Math.PI * 1.94, false);
        fctx.arc(0, 26, 26, Math.PI * 1.92, Math.PI * 1.08, true);
        fctx.closePath();
        fctx.fillStyle = grad;
        fctx.fill();

        if (!flip && eyeScaleY > 0.4) {
            fctx.shadowBlur = 0;
            fctx.beginPath();
            fctx.ellipse(-16, -22, 10, 4.5, -0.5, 0, Math.PI * 2);
            fctx.fillStyle = 'rgba(255, 245, 200, 0.72)';
            fctx.fill();
        }
        fctx.restore();
    }

    function drawSparkleEye(ex, ey, now, phase = 0) {
        const pulse = 1 + Math.sin(now * 0.011 + phase) * 0.1;
        fctx.save();
        fctx.translate(ex, ey);
        fctx.scale(pulse, pulse);
        fctx.shadowColor = '#ff9900';
        fctx.shadowBlur = 32;

        const grad = fctx.createRadialGradient(0, 0, 4, 0, 0, 52);
        grad.addColorStop(0, '#fff2b2');
        grad.addColorStop(0.45, '#ffae1a');
        grad.addColorStop(1, '#ff5500');

        // 4-point star sparkle eye
        fctx.beginPath();
        const outer = 52;
        const inner = 16;
        for (let i = 0; i < 8; i++) {
            const r = i % 2 === 0 ? outer : inner;
            const a = (i * Math.PI) / 4 - Math.PI / 2;
            const x = Math.cos(a) * r;
            const y = Math.sin(a) * r;
            if (i === 0) fctx.moveTo(x, y);
            else fctx.lineTo(x, y);
        }
        fctx.closePath();
        fctx.fillStyle = grad;
        fctx.fill();

        // Tiny companion sparkle dot
        fctx.shadowBlur = 10;
        fctx.beginPath();
        fctx.arc(34, -30, 6.5, 0, Math.PI * 2);
        fctx.fillStyle = '#fff3c4';
        fctx.fill();
        fctx.restore();
    }

    function drawHeartEye(ex, ey, now, phase = 0) {
        const beat = 1 + Math.sin(now * 0.012 + phase) * 0.09;
        fctx.save();
        fctx.translate(ex, ey + 6);
        fctx.scale(beat, beat);
        fctx.shadowColor = '#ff4d2e';
        fctx.shadowBlur = 30;

        const grad = fctx.createLinearGradient(0, -44, 0, 40);
        grad.addColorStop(0, '#ffb36b');
        grad.addColorStop(0.45, '#ff6a33');
        grad.addColorStop(1, '#ff2e2e');

        fctx.beginPath();
        fctx.moveTo(0, 34);
        fctx.bezierCurveTo(-56, -2, -52, -48, -22, -48);
        fctx.bezierCurveTo(-8, -48, 0, -34, 0, -24);
        fctx.bezierCurveTo(0, -34, 8, -48, 22, -48);
        fctx.bezierCurveTo(52, -48, 56, -2, 0, 34);
        fctx.closePath();
        fctx.fillStyle = grad;
        fctx.fill();

        // Glossy heart highlight
        fctx.shadowBlur = 0;
        fctx.beginPath();
        fctx.ellipse(-20, -24, 9, 5, -0.5, 0, Math.PI * 2);
        fctx.fillStyle = 'rgba(255, 240, 220, 0.78)';
        fctx.fill();
        fctx.restore();
    }

    function drawSleepyZ(cx, cy, now) {
        const t = (now * 0.00085) % 1;
        fctx.save();
        fctx.font = '700 32px Inter, sans-serif';
        fctx.textAlign = 'center';
        fctx.shadowColor = '#ff9900';
        fctx.shadowBlur = 14;
        for (let i = 0; i < 2; i++) {
            const p = (t + i * 0.5) % 1;
            fctx.globalAlpha = Math.sin(p * Math.PI) * 0.85;
            fctx.fillStyle = '#ffbe55';
            const size = 24 + p * 14;
            fctx.font = `700 ${Math.round(size)}px Inter, sans-serif`;
            fctx.fillText('z', cx + 115 + p * 34, cy - 82 - p * 46);
        }
        fctx.restore();
    }

    function drawFace(lookX, lookY, blink, hovered, now) {
        const w = faceCanvas.width;
        const h = faceCanvas.height;
        const cx = w / 2;
        const cy = h / 2;

        const bgGrad = fctx.createRadialGradient(cx, cy - 40, 20, cx, cy, w * 0.52);
        bgGrad.addColorStop(0, '#121418');
        bgGrad.addColorStop(0.7, '#060709');
        bgGrad.addColorStop(1, '#020203');
        fctx.fillStyle = bgGrad;
        fctx.fillRect(0, 0, w, h);

        fctx.save();
        fctx.beginPath();
        fctx.ellipse(cx - 105, cy - 125, 58, 22, -0.55, 0, Math.PI * 2);
        fctx.fillStyle = 'rgba(205, 225, 255, 0.14)';
        fctx.fill();
        fctx.restore();

        const idleMs = now - lastInteractionTime;
        let mood = 'round';
        if (forcedMood) {
            mood = forcedMood;
        } else if (isPetting) {
            mood = 'blush';
        } else if (hovered) {
            mood = 'happy';
        } else if (now < autoMoodUntil && autoMood) {
            mood = autoMood;
        } else if (idleMs > 22000) {
            mood = 'sleepy';
        }

        const ox = lookX * 22;
        const oy = -lookY * 16;
        const eyeScaleY = Math.max(0.08, 1 - blink * 0.92);
        const eyeY = cy - 22 + oy;
        const eyeOffsetX = 92;

        if (mood === 'happy') {
            drawArchEye(cx - eyeOffsetX + ox, eyeY + 4, eyeScaleY, hovered);
            drawArchEye(cx + eyeOffsetX + ox, eyeY + 4, eyeScaleY, hovered);
        } else if (mood === 'wink') {
            drawRoundEye(cx - eyeOffsetX + ox, eyeY, eyeScaleY, lookX, lookY, hovered);
            drawArchEye(cx + eyeOffsetX + ox, eyeY + 4, 1.0, hovered);
        } else if (mood === 'blush') {
            drawCheeks(cx, cy, ox, oy, 1.0);
            drawArchEye(cx - eyeOffsetX + ox, eyeY + 8, 0.92, true);
            drawArchEye(cx + eyeOffsetX + ox, eyeY + 8, 0.92, true);
        } else if (mood === 'sparkle') {
            drawCheeks(cx, cy, ox, oy, 0.55);
            drawSparkleEye(cx - eyeOffsetX + ox, eyeY, now, 0);
            drawSparkleEye(cx + eyeOffsetX + ox, eyeY, now, 1.3);
        } else if (mood === 'love') {
            drawCheeks(cx, cy, ox, oy, 1.0);
            drawHeartEye(cx - eyeOffsetX + ox, eyeY, now, 0);
            drawHeartEye(cx + eyeOffsetX + ox, eyeY, now, 0.6);
        } else if (mood === 'curious') {
            drawRoundEye(cx - eyeOffsetX + ox, eyeY - 2, eyeScaleY, lookX, lookY, hovered, 1.08);
            drawRoundEye(cx + eyeOffsetX + ox, eyeY + 6, eyeScaleY, lookX, lookY, hovered, 0.88);
        } else if (mood === 'sleepy') {
            const breathe = Math.sin(now * 0.0022) * 0.08;
            drawArchEye(cx - eyeOffsetX + ox * 0.5, eyeY + 12, 0.68 + breathe, false, true);
            drawArchEye(cx + eyeOffsetX + ox * 0.5, eyeY + 12, 0.68 + breathe, false, true);
            drawSleepyZ(cx, cy, now);
        } else {
            drawRoundEye(cx - eyeOffsetX + ox, eyeY, eyeScaleY, lookX, lookY, hovered);
            drawRoundEye(cx + eyeOffsetX + ox, eyeY, eyeScaleY, lookX, lookY, hovered);
        }

        // Expressive glowing orange mouth
        fctx.save();
        fctx.translate(cx + ox * 0.85, cy + 76 + oy * 0.85);
        fctx.shadowColor = '#ff6a00';
        fctx.shadowBlur = hovered ? 22 : 16;

        const mouthGrad = fctx.createLinearGradient(0, -10, 0, 34);
        mouthGrad.addColorStop(0, '#ff9900');
        mouthGrad.addColorStop(1, '#ff4d00');

        fctx.beginPath();
        if (mood === 'happy' || mood === 'sparkle' || mood === 'love') {
            fctx.moveTo(-44, -6);
            fctx.quadraticCurveTo(0, -12, 44, -6);
            fctx.quadraticCurveTo(46, 36, 0, 38);
            fctx.quadraticCurveTo(-46, 36, -44, -6);
        } else if (mood === 'wink') {
            fctx.moveTo(-34, 0);
            fctx.quadraticCurveTo(4, 28, 38, -4);
            fctx.quadraticCurveTo(22, 32, -10, 26);
            fctx.quadraticCurveTo(-30, 20, -34, 0);
        } else if (mood === 'blush') {
            // Shy little 'w' / sweet smile
            fctx.moveTo(-24, 2);
            fctx.quadraticCurveTo(-10, 18, 0, 8);
            fctx.quadraticCurveTo(10, 18, 24, 2);
            fctx.quadraticCurveTo(10, 26, 0, 16);
            fctx.quadraticCurveTo(-10, 26, -24, 2);
        } else if (mood === 'curious') {
            // Tiny surprised 'o' mouth
            fctx.ellipse(0, 10, 14, 17, 0, 0, Math.PI * 2);
        } else if (mood === 'sleepy') {
            // Calm little breathing dot/oval
            const ry = 8 + Math.sin(now * 0.0022) * 3;
            fctx.ellipse(0, 10, 11, ry, 0, 0, Math.PI * 2);
        } else {
            fctx.moveTo(-32, 0);
            fctx.quadraticCurveTo(0, 26, 32, 0);
            fctx.quadraticCurveTo(20, 30, 0, 30);
            fctx.quadraticCurveTo(-20, 30, -32, 0);
        }
        fctx.closePath();
        fctx.fillStyle = mouthGrad;
        fctx.fill();
        fctx.restore();

        faceTexture.needsUpdate = true;
    }

    // Track cursor across window
    window.addEventListener('pointermove', (e) => {
        const rect = canvas.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) return;
        const centerX = rect.left + rect.width / 2;
        const centerY = rect.top + rect.height / 2;
        const dx = (e.clientX - centerX) / (window.innerWidth * 0.5);
        const dy = (e.clientY - centerY) / (window.innerHeight * 0.5);
        targetMouseX = Math.max(-1, Math.min(1, dx));
        targetMouseY = Math.max(-1, Math.min(1, -dy));
        lastInteractionTime = performance.now();
    }, { passive: true });

    // Hover states
    container.addEventListener('pointerenter', () => {
        isHovered = true;
        lastInteractionTime = performance.now();
        triggerBounce(1.4, 1.8);
    });
    container.addEventListener('pointerleave', () => {
        isHovered = false;
        isPetting = false;
        isPointerDown = false;
        if (longPressTimer) {
            clearTimeout(longPressTimer);
            longPressTimer = null;
        }
    });

    // Touch & pointer activities: tap, double-tap (love + spin), pet/rub (blush), long-press (cozy sleepy)
    const tapMoods = ['wink', 'sparkle', 'blush'];

    container.addEventListener('pointerdown', (e) => {
        isPointerDown = true;
        didLongPress = false;
        petDistance = 0;
        lastPetX = e.clientX;
        lastPetY = e.clientY;
        lastInteractionTime = performance.now();
        squashVel = 4.2; // Cute gentle squish on press

        if (longPressTimer) clearTimeout(longPressTimer);
        longPressTimer = setTimeout(() => {
            if (isPointerDown && !isPetting) {
                didLongPress = true;
                setMood('sleepy', 2600);
                extraTiltZ = 0.14;
            }
        }, 560);
    });

    container.addEventListener('pointermove', (e) => {
        if (!isPointerDown) return;
        const dx = e.clientX - lastPetX;
        const dy = e.clientY - lastPetY;
        lastPetX = e.clientX;
        lastPetY = e.clientY;
        petDistance += Math.hypot(dx, dy);

        if (petDistance > 18) {
            if (longPressTimer) {
                clearTimeout(longPressTimer);
                longPressTimer = null;
            }
            if (!isPetting) {
                isPetting = true;
                wiggleAmp = 0.12;
            }
            lastInteractionTime = performance.now();
            setMood('blush', 1200);
        }
    });

    function handlePointerRelease() {
        if (longPressTimer) {
            clearTimeout(longPressTimer);
            longPressTimer = null;
        }
        if (!isPointerDown) return;
        isPointerDown = false;

        if (isPetting) {
            isPetting = false;
            return;
        }
        if (didLongPress) {
            return;
        }

        const now = performance.now();
        if (now - lastTapTime < 340) {
            tapCount += 1;
        } else {
            tapCount = 1;
        }
        lastTapTime = now;

        if (tapCount >= 2) {
            tapCount = 0;
            setMood('love', 2200);
            triggerSpin();
        } else {
            const mood = tapMoods[tapCycleIdx % tapMoods.length];
            tapCycleIdx += 1;
            setMood(mood, 1450);
            triggerBounce(2.7, 3.4);
        }
    }

    container.addEventListener('pointerup', handlePointerRelease);
    container.addEventListener('pointercancel', handlePointerRelease);

    let lastTime = performance.now();
    function animate(now) {
        requestAnimationFrame(animate);
        const dt = Math.min(0.05, (now - lastTime) / 1000);
        lastTime = now;
        const t = now * 0.001;
        const idle = !forcedMood && !isHovered && !isPetting && (now - lastInteractionTime > 22000);

        // Smooth cursor tracking
        currentLookX += (targetMouseX - currentLookX) * Math.min(1, dt * 8);
        currentLookY += (targetMouseY - currentLookY) * Math.min(1, dt * 8);

        // Spring physics for hop
        hopVel += (-hopY * 95 - hopVel * 11) * dt;
        hopY += hopVel * dt;

        // Spring physics for playful squash & stretch
        squashVel += (-squash * 120 - squashVel * 12) * dt;
        squash += squashVel * dt;
        const clampedSquash = Math.max(-0.18, Math.min(0.18, squash));

        // Spin decay (for double-tap love spin)
        if (Math.abs(spinVel) > 0.01 || Math.abs(spinAngle) > 0.001) {
            spinAngle += spinVel * dt;
            spinVel *= Math.exp(-dt * 4.5);
            if (Math.abs(spinVel) < 0.05) {
                // Gently snap back toward 0 modulo 2*PI
                const target = Math.round(spinAngle / (Math.PI * 2)) * Math.PI * 2;
                spinAngle += (target - spinAngle) * Math.min(1, dt * 10);
                if (Math.abs(target - spinAngle) < 0.003) {
                    spinAngle = 0;
                    spinVel = 0;
                }
            }
        }

        // Gentle wiggle decay (petting / love)
        wiggleAmp *= Math.exp(-dt * 2.2);
        extraTiltZ *= Math.exp(-dt * 2.8);

        const floatSpeed = idle ? 1.2 : 2.1;
        const floatAmp = idle ? 0.065 : 0.09;
        botGroup.position.y = Math.sin(t * floatSpeed) * floatAmp + hopY * 0.14;
        botGroup.rotation.y = currentLookX * 0.34 + Math.sin(t * 1.1) * 0.04 + spinAngle;
        botGroup.rotation.x = -currentLookY * 0.24 + Math.cos(t * 1.4) * 0.03 + (idle ? 0.08 : 0);
        botGroup.rotation.z =
            Math.sin(t * 0.9) * 0.03 +
            Math.sin(t * 16) * wiggleAmp +
            extraTiltZ +
            (forcedMood === 'curious' ? 0.1 : 0);

        const baseScale = isHovered ? 1.07 : (idle ? 0.97 : 1.0);
        const sx = baseScale * (1 + clampedSquash);
        const sy = baseScale * (1 - clampedSquash);
        botGroup.scale.lerp(new THREE.Vector3(sx, sy, baseScale), Math.min(1, dt * 14));

        // Blinking state machine (disabled when sleepy/happy/love/sparkle)
        if (blinkState === 'open' && now >= nextBlinkTime && !idle) {
            blinkState = 'closing';
        } else if (blinkState === 'closing') {
            blinkAmount += dt * 11;
            if (blinkAmount >= 1) {
                blinkAmount = 1;
                blinkState = 'opening';
            }
        } else if (blinkState === 'opening') {
            blinkAmount -= dt * 9;
            if (blinkAmount <= 0) {
                blinkAmount = 0;
                blinkState = 'open';
                nextBlinkTime = now + 2600 + Math.random() * 2400;
            }
        }

        // Periodic playful micro-expressions when idle-awake
        if (!forcedMood && !isHovered && !isPetting && !idle && now >= nextAutoMoodTime) {
            const pool = ['wink', 'sparkle', 'blush'];
            autoMood = pool[Math.floor(Math.random() * pool.length)];
            autoMoodUntil = now + 1450;
            nextAutoMoodTime = now + 6800 + Math.random() * 4800;
        }

        drawFace(currentLookX, currentLookY, blinkAmount, isHovered || isPetting, now);
        renderer.render(scene, camera);
    }

    drawFace(0, 0, 0, false, performance.now());
    requestAnimationFrame(animate);
})();
