import { useState } from 'react';
import PredictionForm from './components/PredictionForm';
import ChatInterface from './components/ChatInterface';
import type { PredictResponse } from './types';

export default function App() {
  const [predictionResult, setPredictionResult] = useState<PredictResponse | null>(null);

  return (
    <div className="min-h-screen bg-slate-50">

      <header className="sticky top-0 z-50 bg-white/90 backdrop-blur-sm border-b border-slate-100 shadow-card">
        <div className="max-w-4xl mx-auto px-4 sm:px-6 h-15 flex items-center" style={{ height: '60px' }}>
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-xl bg-brand-600 flex items-center justify-center shadow-card">
              <svg className="w-4 h-4 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5}
                  d="M4.318 6.318a4.5 4.5 0 000 6.364L12 20.364l7.682-7.682a4.5 4.5 0 00-6.364-6.364L12 7.636l-1.318-1.318a4.5 4.5 0 00-6.364 0z" />
              </svg>
            </div>
            <span className="font-bold text-base text-slate-800 tracking-tight">
              Obesity<span className="text-brand-600">IQ</span>
            </span>
          </div>
        </div>
      </header>

      <div className="bg-white border-b border-slate-100">
        <div className="max-w-4xl mx-auto px-4 sm:px-6 py-12 sm:py-16 text-center">
          <span className="inline-flex items-center gap-1.5 badge bg-brand-50 text-brand-600 border border-brand-100 mb-4">
            <span className="w-1.5 h-1.5 rounded-full bg-brand-500 animate-pulse-slow" />
            AI-Powered Health Assessment
          </span>
          <h1 className="text-3xl sm:text-4xl font-extrabold text-slate-900 tracking-tight mb-4 leading-tight">
            Know Your{' '}
            <span className="text-brand-600">Health Profile</span>
          </h1>
          <p className="text-slate-500 text-base sm:text-lg max-w-lg mx-auto leading-relaxed">
            Enter your physical metrics to receive an evidence-based obesity classification,
            then chat with your personal AI dietetic advisor.
          </p>
          <div className="flex flex-wrap justify-center gap-2 mt-6">
            {['17 Features Analyzed', '7 Obesity Classes', 'Gemini AI Chat', 'Evidence-Based'].map(tag => (
              <span key={tag} className="badge bg-slate-100 text-slate-500 border border-slate-200 text-xs">
                {tag}
              </span>
            ))}
          </div>
        </div>
      </div>

      <main className="max-w-4xl mx-auto px-4 sm:px-6 py-10 sm:py-14">
        <PredictionForm onResult={setPredictionResult} />
        <ChatInterface predictionContext={predictionResult} />
      </main>

      <footer className="border-t border-slate-100 bg-white mt-8">
        <div className="max-w-4xl mx-auto px-4 sm:px-6 py-5 flex flex-wrap items-center justify-between gap-3">
          <p className="text-xs text-slate-400">
            © 2025 ObesityIQ · Built with React, TypeScript &amp; FastAPI.
          </p>
          <p className="text-xs text-slate-400">
            ⚕️ Not a substitute for professional medical advice.
          </p>
        </div>
      </footer>
    </div>
  );
}
