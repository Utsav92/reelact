'use client';
import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js';

export default function PointCloud({ url }: { url: string }) {
  const host = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = host.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(el.clientWidth, el.clientHeight);
    renderer.setPixelRatio(devicePixelRatio);
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, el.clientWidth / el.clientHeight, 0.01, 50);
    camera.position.set(0, 0, 0.6);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0, -1.5);
    let disposed = false;
    new PLYLoader().load(url, geometry => {
      if (!disposed) scene.add(new THREE.Points(geometry, new THREE.PointsMaterial({ size: 0.012, vertexColors: true })));
    });
    renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
    return () => { disposed = true; renderer.setAnimationLoop(null); controls.dispose(); renderer.dispose(); el.innerHTML = ''; };
  }, [url]);
  return <div ref={host} className="w-full h-[56vh] rounded-lg overflow-hidden bg-black" />;
}
