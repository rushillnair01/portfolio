// Everything written on the site comes from this file.

export const profile = {
  name: 'Rushill Nair',
  tagline:
    "I’m interested in machine learning and computer vision, and in understanding how intelligent systems can make sense of the world around us. I enjoy going deep into the ideas behind them, experimenting with different approaches, and building things that work beyond theory.",
  location: 'Bengaluru, India',
  email: 'rushillnair45@gmail.com',
  links: [
    { label: 'LinkedIn', href: 'https://www.linkedin.com/in/rushill-nair-8ab416251' },
    { label: 'Resume', href: './Rushill_Nair_Resume.pdf' },
  ],

  uie: {
    title: 'Underwater image enhancement',
    context: 'AIRL, Dept. of Aerospace Engineering, IISc, under Prof. Suresh Sundaram',
    summary:
      'Water absorbs red light first and scatters the rest, so underwater photos come out green, blue and flat. This work restores their colour and contrast with novel model architectures built from scratch, bringing together deep learning, signal processing and the physics of how light travels underwater, and designed to hold up even in waters they were never trained on.',
    hint: 'Move across the image to compare',
    hintTouch: 'Drag across the image to compare',
    scenes: [0, 1, 2, 3].map((i) => ({ raw: `./demos/uie-${i}-raw.webp`, enhanced: `./demos/uie-${i}-enhanced.webp` })),
  },

  tyre: {
    title: 'ForceCast',
    context: 'Mahindra Group, AI Division',
    summary:
      'Measuring the forces at each wheel normally means fitting a test vehicle with expensive transducers. ForceCast predicts them from signals the car already logs (CAN, accelerometers, suspension), using an ensemble trained on more than 10 million sensor points across terrains.',
    outcomes: [
      { k: 'Prediction error', v: '14% → 3% SMAPE' },
      { k: 'Testing cycles', v: '3 months shorter' },
      { k: 'Instrumentation and trials', v: '₹2.5 lakh a day saved' },
    ],
    stack: 'XGBoost, Optuna, FastAPI, Vertex AI',
    note: 'Illustration with simulated signals, not Mahindra data.',
  },

  more: [
    {
      title: 'AgriRAG',
      context: 'IEEE publication, NMIT',
      summary:
        'Crop-yield forecasting for climate-vulnerable districts in Karnataka, combining statistical and deep sequence models with retrieval over government reports so each prediction comes with its evidence.',
    },
    {
      title: 'Flood discharge forecasting',
      context: 'IISc, ICWaR',
      summary:
        'Multi-horizon forecasts with Monte Carlo uncertainty bands, halving daily error compared with static models.',
    },
  ],

  experience: [
    { when: 'Current', where: 'Artificial Intelligence and Robotics Laboratory (AIRL), Department of Aerospace Engineering, Indian Institute of Science', what: 'Project Associate, computer vision research' },
    { when: 'Aug 2025 – Feb 2026', where: 'Mahindra Group', what: 'Data Science GET, AI Division' },
    { when: 'Feb – May 2025', where: 'LiquidMindAI', what: 'Applied AI intern' },
    { when: 'Apr 2024 – Feb 2025', where: 'Indian Institute of Science, ICWaR', what: 'Machine learning research intern' },
    { when: '2021 – 2025', where: 'Nitte Meenakshi Institute of Technology', what: 'B.E., Electronics and Communication Engineering' },
  ],

  about: [
    'I came to machine learning through electronics and communication engineering, and have worked on forecasting, retrieval systems and vehicle dynamics before turning to computer vision.',
    'Outside work I am a semi-professional drummer, placing in the top ten at Mood Indigo (IIT Bombay) and Waves (BITS Goa).',
  ],
  facts: [
    { k: 'Now', v: 'Artificial Intelligence and Robotics Laboratory (AIRL), Department of Aerospace Engineering, Indian Institute of Science' },
    { k: 'Advisor', v: 'Prof. Suresh Sundaram' },
    { k: 'Tools', v: 'PyTorch, scikit-learn, XGBoost, LangChain, FastAPI, Docker' },
  ],
};
