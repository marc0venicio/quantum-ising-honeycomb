import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

// Imperative three.js scene: the honeycomb lattice lies in the horizontal
// plane; on every site an arrow shows the saddle-point spin of its sub-rede,
// (sin θ, 0, cos θ) in spin space, drawn with spin z = vertical (three.js Y)
// and spin x = three.js X.  Drifting chevrons show the fields: Ω along x
// (violeta), h along z (neutro).  React only feeds targets; the loop eases the
// arrows towards them.

export interface Ink {
  a: string; b: string; c: string; neutral: string; text: string; axis: string; surface: string;
}

const SPACING = 1.35;    // bond length in scene units
const RADIUS = 6.2;      // keep sites within this distance of the centre
const ARROW = 0.95;      // arrow length
const N_FLOW = 70;       // chevrons per field

type Sub = "A" | "B";
interface Site { pos: THREE.Vector3; sub: Sub }

function honeycomb(): { sites: Site[]; bonds: [number, number][] } {
  const a1 = new THREE.Vector2(1.5, Math.sqrt(3) / 2);
  const a2 = new THREE.Vector2(1.5, -Math.sqrt(3) / 2);
  const deltas = [new THREE.Vector2(1, 0), new THREE.Vector2(-0.5, Math.sqrt(3) / 2), new THREE.Vector2(-0.5, -Math.sqrt(3) / 2)];
  const key = (v: THREE.Vector2) => `${Math.round(v.x * 1000)},${Math.round(v.y * 1000)}`;
  const index = new Map<string, number>();
  const sites: Site[] = [];
  const add = (v: THREE.Vector2, sub: Sub) => {
    if (v.length() * SPACING > RADIUS) return;
    index.set(key(v), sites.length);
    sites.push({ pos: new THREE.Vector3(v.x * SPACING, 0, v.y * SPACING), sub });
  };
  const offset = new THREE.Vector2(-0.5, 0); // centre the cluster on a hexagon
  for (let i = -8; i <= 8; i++)
    for (let j = -8; j <= 8; j++) {
      const r = a1.clone().multiplyScalar(i).add(a2.clone().multiplyScalar(j)).add(offset);
      add(r, "A");
      add(r.clone().add(deltas[0]), "B");
    }
  const bonds: [number, number][] = [];
  sites.forEach((s, i) => {
    if (s.sub !== "A") return;
    const r = new THREE.Vector2(s.pos.x / SPACING, s.pos.z / SPACING);
    for (const d of deltas) {
      const j = index.get(key(r.clone().add(d)));
      if (j !== undefined) bonds.push([i, j]);
    }
  });
  return { sites, bonds };
}

function arrowGeometry(): THREE.BufferGeometry {
  const head = 0.3, r = 0.055;
  const shaft = new THREE.CylinderGeometry(r, r, ARROW - head, 14);
  shaft.translate(0, (ARROW - head) / 2 - ARROW / 2, 0);
  const cone = new THREE.ConeGeometry(r * 2.6, head, 20);
  cone.translate(0, ARROW / 2 - head / 2, 0);
  return mergeGeometries([shaft, cone])!;
}

function chevronGeometry(): THREE.BufferGeometry {
  const g = new THREE.ConeGeometry(0.07, 0.34, 3);
  return g; // points along +Y; instances are rotated to the field direction
}

function textSprite(text: string, color: string): THREE.Sprite {
  const c = document.createElement("canvas");
  c.width = 128; c.height = 64;
  const g = c.getContext("2d")!;
  g.font = "italic 600 40px 'Fraunces Variable', Georgia, serif";
  g.fillStyle = color; g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(text, 64, 34);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }));
  s.scale.set(0.9, 0.45, 1);
  return s;
}

export class LatticeScene {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100);
  private controls: OrbitControls;
  private ro: ResizeObserver;
  private raf = 0;
  private timer = new THREE.Timer();
  private reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  private fit = 1; // camera distance factor so the lattice fits narrow screens

  private sites: Site[];
  private arrows: Record<Sub, THREE.InstancedMesh>;
  private dots: Record<Sub, THREE.InstancedMesh>;
  private bondMat: THREE.MeshStandardMaterial;
  private flowOmega: THREE.InstancedMesh;
  private flowH: THREE.InstancedMesh;
  private seedsOmega: THREE.Vector3[] = [];
  private seedsH: THREE.Vector3[] = [];
  private axes = new THREE.Group();

  private target = { A: 0, B: Math.PI };
  private theta = { A: 0, B: Math.PI };
  private fields = { h: 0, Omega: 0 };
  private shown = { h: 0, Omega: 0 };

  constructor(private host: HTMLElement, ink: Ink) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    host.appendChild(this.renderer.domElement);

    this.camera.position.set(7.5, 6.5, 11.5);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0.2, 0);
    this.controls.enableDamping = true;
    this.controls.enablePan = false;
    this.controls.minDistance = 7;
    this.controls.maxDistance = 26;
    this.controls.maxPolarAngle = Math.PI * 0.82;
    this.controls.autoRotate = !this.reduced;
    this.controls.autoRotateSpeed = 0.6;

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(5, 10, 7);
    this.scene.add(sun);

    // lattice: bonds as thin cylinders, sites as small spheres
    const { sites, bonds } = honeycomb();
    this.sites = sites;
    this.bondMat = new THREE.MeshStandardMaterial({ transparent: true, roughness: 0.8 });
    const bondGeo = new THREE.CylinderGeometry(0.025, 0.025, 1, 6);
    const bondMesh = new THREE.InstancedMesh(bondGeo, this.bondMat, bonds.length);
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0);
    bonds.forEach(([i, j], k) => {
      const p = sites[i].pos, r = sites[j].pos;
      const d = r.clone().sub(p);
      q.setFromUnitVectors(up, d.clone().normalize());
      m.compose(p.clone().add(r).multiplyScalar(0.5), q, new THREE.Vector3(1, d.length(), 1));
      bondMesh.setMatrixAt(k, m);
    });
    this.scene.add(bondMesh);

    const arrowGeo = arrowGeometry();
    const dotGeo = new THREE.SphereGeometry(0.1, 16, 12);
    const make = (geo: THREE.BufferGeometry, sub: Sub) => {
      const mesh = new THREE.InstancedMesh(geo, new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.05 }), sites.filter((s) => s.sub === sub).length);
      mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      this.scene.add(mesh);
      return mesh;
    };
    this.arrows = { A: make(arrowGeo, "A"), B: make(arrowGeo, "B") };
    this.dots = { A: make(dotGeo, "A"), B: make(dotGeo, "B") };
    for (const sub of ["A", "B"] as Sub[]) {
      let k = 0;
      for (const s of sites) if (s.sub === sub) this.dots[sub].setMatrixAt(k++, m.makeTranslation(s.pos.x, s.pos.y, s.pos.z));
    }

    // field chevrons
    const rand = (lo: number, hi: number) => lo + Math.random() * (hi - lo);
    for (let i = 0; i < N_FLOW; i++) {
      this.seedsOmega.push(new THREE.Vector3(rand(-RADIUS, RADIUS), rand(-0.9, 1.6), rand(-RADIUS, RADIUS)));
      this.seedsH.push(new THREE.Vector3(rand(-RADIUS, RADIUS), rand(-1.5, 2.5), rand(-RADIUS, RADIUS)));
    }
    const flowMat = () => new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, opacity: 0 });
    this.flowOmega = new THREE.InstancedMesh(chevronGeometry(), flowMat(), N_FLOW);
    this.flowH = new THREE.InstancedMesh(chevronGeometry(), flowMat(), N_FLOW);
    this.flowOmega.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.flowH.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.scene.add(this.flowOmega, this.flowH);

    this.axes.position.set(-RADIUS + 0.9, 0, RADIUS - 1.6);
    this.scene.add(this.axes);

    this.setTheme(ink);
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(host);
    this.resize();
    this.loop();
  }

  setAngles(thetaA: number, thetaB: number) {
    this.target.A = thetaA;
    this.target.B = thetaB;
  }

  setFields(h: number, Omega: number) {
    this.fields.h = h;
    this.fields.Omega = Omega;
  }

  setAutoRotate(on: boolean) {
    this.controls.autoRotate = on;
  }

  resetCamera() {
    this.camera.position.set(7.5, 6.5, 11.5).multiplyScalar(this.fit);
    this.controls.target.set(0, 0.2, 0);
    this.controls.update();
  }

  setTheme(ink: Ink) {
    (this.arrows.A.material as THREE.MeshStandardMaterial).color.set(ink.a);
    (this.arrows.B.material as THREE.MeshStandardMaterial).color.set(ink.b);
    (this.dots.A.material as THREE.MeshStandardMaterial).color.set(ink.a);
    (this.dots.B.material as THREE.MeshStandardMaterial).color.set(ink.b);
    this.bondMat.color.set(ink.text);
    (this.flowOmega.material as THREE.MeshBasicMaterial).color.set(ink.c);
    (this.flowH.material as THREE.MeshBasicMaterial).color.set(ink.neutral);

    // spin-space axes gizmo: z up, x along the transverse field
    this.axes.clear();
    const axis = (dir: THREE.Vector3, color: string, label: string) => {
      const arrow = new THREE.ArrowHelper(dir, new THREE.Vector3(), 1.3, color, 0.28, 0.14);
      this.axes.add(arrow);
      const s = textSprite(label, color);
      s.position.copy(dir.clone().multiplyScalar(1.75));
      this.axes.add(s);
    };
    axis(new THREE.Vector3(0, 1, 0), ink.text, "z");
    axis(new THREE.Vector3(1, 0, 0), ink.c, "x");
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    this.controls.dispose();
    this.scene.traverse((o) => {
      const mesh = o as THREE.Mesh;
      mesh.geometry?.dispose();
      const mat = mesh.material as THREE.Material | THREE.Material[] | undefined;
      (Array.isArray(mat) ? mat : mat ? [mat] : []).forEach((x) => {
        (x as THREE.SpriteMaterial).map?.dispose();
        x.dispose();
      });
    });
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }

  private resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    // pull the camera back on portrait screens, keeping the user's direction
    const fit = Math.min(Math.max(1.25 / this.camera.aspect, 1), 2.2);
    if (fit !== this.fit) {
      const offset = this.camera.position.clone().sub(this.controls.target).multiplyScalar(fit / this.fit);
      this.camera.position.copy(this.controls.target).add(offset);
      this.fit = fit;
      this.controls.maxDistance = 26 * fit;
    }
  }

  private loop = (now?: number) => {
    this.raf = requestAnimationFrame(this.loop);
    this.timer.update(now);
    const dt = Math.min(this.timer.getDelta(), 0.1);
    const t = this.timer.getElapsed();
    const ease = 1 - Math.exp(-dt * 7);
    this.theta.A += (this.target.A - this.theta.A) * ease;
    this.theta.B += (this.target.B - this.theta.B) * ease;
    this.shown.h += (this.fields.h - this.shown.h) * ease;
    this.shown.Omega += (this.fields.Omega - this.shown.Omega) * ease;

    // spins
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), one = new THREE.Vector3(1, 1, 1);
    const up = new THREE.Vector3(0, 1, 0);
    for (const sub of ["A", "B"] as Sub[]) {
      const th = this.theta[sub];
      q.setFromUnitVectors(up, new THREE.Vector3(Math.sin(th), Math.cos(th), 0));
      let k = 0;
      for (const s of this.sites) {
        if (s.sub !== sub) continue;
        m.compose(s.pos, q, one);
        this.arrows[sub].setMatrixAt(k++, m);
      }
      this.arrows[sub].instanceMatrix.needsUpdate = true;
      this.dots[sub].instanceMatrix.needsUpdate = true;
    }

    // bonds: opacity follows the Ising correlation −cos θ_A cos θ_B of a bond
    const corr = Math.max(0, -Math.cos(this.theta.A) * Math.cos(this.theta.B));
    this.bondMat.opacity = 0.12 + 0.55 * corr;

    // field chevrons drift along their field, faster and denser as it grows
    const drift = (mesh: THREE.InstancedMesh, seeds: THREE.Vector3[], value: number, scale: number, dir: "x" | "y") => {
      const s = Math.min(value / scale, 1);
      (mesh.material as THREE.MeshBasicMaterial).opacity = 0.6 * s;
      mesh.visible = s > 0.01;
      if (!mesh.visible) return;
      const speed = this.reduced ? 0 : 0.6 + 1.4 * s;
      const rot = dir === "x" ? q.setFromAxisAngle(new THREE.Vector3(0, 0, 1), -Math.PI / 2) : q.identity();
      const shown = Math.round(seeds.length * (0.35 + 0.65 * s));
      seeds.forEach((p, i) => {
        const v = p.clone();
        if (dir === "x") v.x = ((p.x + RADIUS + speed * t) % (2 * RADIUS)) - RADIUS;
        else v.y = ((p.y + 1.5 + speed * t * 0.5) % 4) - 1.5;
        m.compose(v, rot, i < shown ? one : new THREE.Vector3(0, 0, 0));
        mesh.setMatrixAt(i, m);
      });
      mesh.instanceMatrix.needsUpdate = true;
    };
    drift(this.flowOmega, this.seedsOmega, this.shown.Omega, 3, "x");
    drift(this.flowH, this.seedsH, this.shown.h, 4, "y");

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };
}
