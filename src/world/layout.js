// Master placement & camera bookmark specification for Arcadia Valley.
// All landmarks align with the SDF plateaus in terrainMath.js.

export const LANDMARKS = {
  castle: {
    pos: [-8, 22.0, -68],
    rotY: 0.14,
    scale: 1.0
  },
  abbey: {
    pos: [58, 16.5, -36],
    rotY: -0.82,
    scale: 1.0
  },
  windmill: {
    pos: [76, 15.0, 14],
    rotY: -0.78,
    scale: 1.0
  },
  villa: {
    pos: [-52, 10.5, 44],
    rotY: 0.68,
    scale: 1.0
  },
  belvedere: {
    pos: [24.5, 2.15, 5.5],
    rotY: -1.85,
    scale: 1.0
  },
  fountain: {
    pos: [18.5, 2.15, 6.2],
    rotY: 0.0,
    scale: 1.0
  },
  bridge: {
    pos: [-38.0, 0.25, -4.0],
    rotY: 0.85,
    scale: 1.0
  },
  aqueduct: {
    // Spans across western waterfall gorge
    start: [-86, -15],
    end: [-38, -42],
    deckY: 20.5
  },
  waterfall: {
    top: [-78, 25.5, -39],
    bottom: [-74, -0.2, -35.5]
  },
  pier: {
    pos: [8.0, 0.28, 26.5],
    rotY: 0.12
  },
  rowboat: {
    pos: [4.2, 0.04, 21.8],
    rotY: 0.62
  }
};

// Hot air balloons drifting across the golden valley sky
export const BALLOONS = [
  { base: [-42, 47, -44], ampY: 2.8, driftR: 7.5, speed: 0.10, phase: 0.2, scale: 1.18, palette: 0 },
  { base: [30, 51, -50], ampY: 3.2, driftR: 8.5, speed: 0.09, phase: 1.8, scale: 1.08, palette: 1 },
  { base: [-66, 55, -8], ampY: 2.5, driftR: 7.0, speed: 0.10, phase: 3.2, scale: 0.98, palette: 2 },
  { base: [56, 44, 16], ampY: 2.6, driftR: 6.5, speed: 0.11, phase: 4.7, scale: 0.94, palette: 3 },
  { base: [4, 60, -82], ampY: 3.4, driftR: 9.5, speed: 0.08, phase: 2.4, scale: 1.12, palette: 4 }
];

// Ancient Roman Marble Busts on fluted plinths along iconic promenades
export const ROMAN_BUSTS = [
  // Castle upper terrace promenade (4 busts flanking the view & centered Grand Stairway)
  { x: -16.5, z: -43.0, rotY: 0.35, variant: 0 },
  { x: -11.4, z: -41.4, rotY: 0.18, variant: 1 },
  { x: -0.6, z: -41.2, rotY: -0.18, variant: 0 },
  { x: 1.8, z: -43.2, rotY: -0.35, variant: 1 },
  // Grapevine Pergola promenade entrances & alcoves
  { x: -9.5, z: 48.2, rotY: -0.6, variant: 0 },
  { x: -21.5, z: 45.0, rotY: -0.3, variant: 1 },
  { x: -36.5, z: 36.2, rotY: 0.4, variant: 0 },
  // Lakeside Belvedere & Fountain garden
  { x: 21.5, z: 1.2, rotY: -2.2, variant: 1 },
  { x: 22.0, z: 10.6, rotY: -1.1, variant: 0 },
  // Abbey cloister terrace
  { x: 49.5, z: -31.5, rotY: -0.9, variant: 1 }
];

// Grazing White Horses on sunlit lush wildflower & golden-oat meadows (clear of steep riverbanks & de-overlapped across sightlines!)
export const HORSES = [
  { x: 38.8, z: 27.6, rotY: -0.9, scale: 1.08, walkRadius: 1.1, walkSpeed: 0.13, phase: 2.2, grazing: false },
  { x: 42.6, z: 29.4, rotY: 2.1, scale: 1.02, walkRadius: 0.0, walkSpeed: 0.0, phase: 1.4, grazing: true },
  { x: 46.1, z: 30.8, rotY: -0.45, scale: 0.98, walkRadius: 0.75, walkSpeed: 0.11, phase: 0.15, grazing: false },
  { x: 44.8, z: 23.8, rotY: -1.6, scale: 1.05, walkRadius: 0.0, walkSpeed: 0.0, phase: 4.1, grazing: true },
  { x: 41.2, z: 22.2, rotY: 0.7, scale: 1.0, walkRadius: 1.4, walkSpeed: 0.12, phase: 5.0, grazing: false }
];

// Woolly Sheep Flocks on the eastern emerald slopes
export const SHEEP = [
  // Flock A — sunlit lush meadow slope near cypress alley
  { x: 44.2, z: 34.0, rotY: 0.4, scale: 1.0 },
  { x: 46.2, z: 32.8, rotY: 1.8, scale: 0.92 },
  { x: 47.6, z: 35.4, rotY: -0.9, scale: 1.05 },
  { x: 43.0, z: 35.8, rotY: 2.6, scale: 0.88 },
  { x: 45.4, z: 37.2, rotY: 0.1, scale: 0.96 },
  { x: 48.6, z: 33.8, rotY: -2.1, scale: 1.02 },
  { x: 42.2, z: 33.2, rotY: 1.1, scale: 0.84 },
  { x: 47.0, z: 37.6, rotY: -1.4, scale: 0.94 },
  { x: 49.8, z: 36.2, rotY: 2.9, scale: 1.0 },
  // Flock B — hillside below windmill & lavender
  { x: 56.0, z: 22.0, rotY: -0.6, scale: 1.04 },
  { x: 58.2, z: 20.5, rotY: 1.5, scale: 0.9 },
  { x: 59.8, z: 23.2, rotY: -2.3, scale: 0.98 },
  { x: 54.5, z: 24.8, rotY: 0.8, scale: 0.86 },
  { x: 57.5, z: 25.6, rotY: 2.4, scale: 1.02 },
  { x: 61.5, z: 21.8, rotY: -1.1, scale: 0.95 },
  { x: 63.0, z: 24.4, rotY: 0.2, scale: 0.91 },
  { x: 53.2, z: 21.2, rotY: -1.9, scale: 1.0 },
  { x: 60.4, z: 26.2, rotY: 1.9, scale: 0.87 }
];

// Curated Camera Bookmarks
export const CAMERA_BOOKMARKS = [
  {
    id: 'vista',
    label: '黄金全景',
    pos: [25, 22.0, 71],
    target: [-8, 15.0, -25]
  },
  {
    id: 'pergola',
    label: '葡萄藤长廊',
    pos: [-11.5, 9.2, 47.0],
    target: [-32.0, 8.8, 34.5]
  },
  {
    id: 'castle',
    label: '山崖城堡',
    pos: [12, 26.5, -22],
    target: [-8, 33.0, -68]
  },
  {
    id: 'belvedere',
    label: '喷泉与湖畔',
    pos: [4.5, 6.2, 16.5],
    target: [22.0, 5.2, 5.5]
  },
  {
    id: 'aqueduct',
    label: '罗马水渠瀑布',
    pos: [-34, 15.5, 16],
    target: [-66, 13.5, -30]
  },
  {
    id: 'abbey',
    label: '修道院与牧场',
    pos: [22, 12.5, 44],
    target: [58, 22.0, -24]
  },
  {
    id: 'balloons',
    label: '云端热气球',
    pos: [-18, 54.0, 32],
    target: [-10, 40.0, -52]
  }
];
