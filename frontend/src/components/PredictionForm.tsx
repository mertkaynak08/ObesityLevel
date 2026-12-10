import React, { useState } from 'react';
import { API_BASE } from '../config/api';
import type { PredictRequest, PredictResponse } from '../types';

const DEFAULT_FORM: PredictRequest = {
  Gender: 'Male',
  Age: 25,
  Height: 1.75,
  Weight: 75,
  family_history_with_overweight: 'no',
  FAVC: 'no',
  FCVC: 2,
  NCP: 3,
  CAEC: 'Sometimes',
  SMOKE: 'no',
  CH2O: 2,
  SCC: 'no',
  FAF: 1,
  TUE: 1,
  CALC: 'Sometimes',
  MTRANS: 'Public_Transportation',
};

interface Props {
  onResult: (result: PredictResponse) => void;
}

const OBESITY_CONFIG: Record<string, {
  textColor: string;
  bgColor: string;
  borderColor: string;
  barColor: string;
  icon: string;
  description: string;
}> = {
  'Insufficient_Weight': {
    textColor: 'text-sky-700',    bgColor: 'bg-sky-50',     borderColor: 'border-sky-200',
    barColor: '#0ea5e9', icon: '⚡', description: 'Below healthy weight range',
  },
  'Normal_Weight': {
    textColor: 'text-emerald-700', bgColor: 'bg-emerald-50', borderColor: 'border-emerald-200',
    barColor: '#16a34a', icon: '✅', description: 'Healthy weight range',
  },
  'Overweight_Level_I': {
    textColor: 'text-amber-700',  bgColor: 'bg-amber-50',   borderColor: 'border-amber-200',
    barColor: '#d97706', icon: '⚠️', description: 'Slightly above healthy range',
  },
  'Overweight_Level_II': {
    textColor: 'text-orange-700', bgColor: 'bg-orange-50',  borderColor: 'border-orange-200',
    barColor: '#ea580c', icon: '⚠️', description: 'Moderately above healthy range',
  },
  'Obesity_Type_I': {
    textColor: 'text-red-700',    bgColor: 'bg-red-50',     borderColor: 'border-red-200',
    barColor: '#dc2626', icon: '🔴', description: 'Obesity — Class I',
  },
  'Obesity_Type_II': {
    textColor: 'text-red-800',    bgColor: 'bg-red-50',     borderColor: 'border-red-300',
    barColor: '#b91c1c', icon: '🔴', description: 'Obesity — Class II',
  },
  'Obesity_Type_III': {
    textColor: 'text-rose-900',   bgColor: 'bg-rose-50',    borderColor: 'border-rose-300',
    barColor: '#9f1239', icon: '🔴', description: 'Obesity — Class III (Severe)',
  },
};

function ResultCard({ result }: { result: PredictResponse }) {
  const cfg = OBESITY_CONFIG[result.predicted_class] ?? {
    textColor: 'text-brand-700', bgColor: 'bg-brand-50', borderColor: 'border-brand-200',
    barColor: '#2563eb', icon: '📊', description: 'Obesity classification',
  };

  const topProbs = Object.entries(result.probabilities)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5);

  const mainProb = (result.probabilities[result.predicted_class] ?? 0) * 100;

  return (
    <div className={`animate-slide-up mt-8 rounded-2xl border ${cfg.borderColor} ${cfg.bgColor} overflow-hidden shadow-card-md`}>
      <div className="px-6 py-5 flex flex-wrap items-start justify-between gap-4">
        <div>
          <p className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">Prediction Result</p>
          <div className="flex items-center gap-3">
            <span className="text-3xl leading-none">{cfg.icon}</span>
            <div>
              <h2 className={`text-xl font-bold ${cfg.textColor}`}>
                {result.predicted_class.replace(/_/g, ' ')}
              </h2>
              <p className="text-sm text-slate-500 mt-0.5">{cfg.description}</p>
            </div>
          </div>
        </div>
        <div className="text-right">
          <p className="text-xs text-slate-400 mb-1">Confidence</p>
          <p className={`text-4xl font-extrabold ${cfg.textColor}`}>
            {mainProb.toFixed(1)}<span className="text-xl font-semibold">%</span>
          </p>
        </div>
      </div>

      <div className="px-6 py-5 border-t border-slate-100 bg-white/60">
        <p className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-3">
          Class Probabilities
        </p>
        <div className="space-y-3">
          {topProbs.map(([cls, prob]) => {
            const isMain = cls === result.predicted_class;
            return (
              <div key={cls}>
                <div className="flex justify-between text-xs mb-1.5">
                  <span className={isMain ? `font-semibold ${cfg.textColor}` : 'text-slate-500'}>
                    {cls.replace(/_/g, ' ')}
                  </span>
                  <span className={isMain ? `font-bold ${cfg.textColor}` : 'text-slate-400'}>
                    {(prob * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="progress-bar-track">
                  <div
                    className="progress-bar-fill"
                    style={{
                      width: `${prob * 100}%`,
                      background: isMain ? cfg.barColor : '#cbd5e1',
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="px-6 py-3 border-t border-slate-100 bg-white/40 flex flex-wrap items-center justify-between gap-3">
        <div className="flex gap-4 text-xs text-slate-400">
          <span>Model: <span className="text-slate-600 font-medium">{result.model_name}</span></span>
          <span>Test F1: <span className="text-slate-600 font-medium">{(result.model_test_f1 * 100).toFixed(1)}%</span></span>
        </div>
        <span className="text-xs text-brand-600 font-medium flex items-center gap-1">
          <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
          </svg>
          Loaded into AI Chat
        </span>
      </div>
    </div>
  );
}

function SelectField({
  label, id, value, onChange, options, hint,
}: {
  label: string; id: string; value: string;
  onChange: (v: string) => void;
  options: { value: string; label: string }[];
  hint?: string;
}) {
  return (
    <div className="space-y-1">
      <label className="form-label" htmlFor={id}>{label}</label>
      {hint && <p className="text-xs text-slate-400 -mt-0.5 mb-1">{hint}</p>}
      <select
        id={id}
        className="form-select"
        value={value}
        onChange={e => onChange(e.target.value)}
      >
        {options.map(o => (
          <option key={o.value} value={o.value}>{o.label}</option>
        ))}
      </select>
    </div>
  );
}

function RangeField({
  label, id, value, onChange, min, max, step, unit, hint,
}: {
  label: string; id: string; value: number;
  onChange: (v: number) => void;
  min: number; max: number; step: number; unit: string;
  hint?: string;
}) {
  const pct = ((value - min) / (max - min)) * 100;

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between">
        <label className="form-label mb-0" htmlFor={id}>{label}</label>
        <span className="text-sm font-semibold text-brand-600 tabular-nums">
          {value}{unit}
        </span>
      </div>
      {hint && <p className="text-xs text-slate-400 mb-1">{hint}</p>}
      <div className="pt-1">
        <input
          id={id}
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={e => onChange(parseFloat(e.target.value))}
          className="range-slider"
          style={{
            background: `linear-gradient(to right, #2563eb ${pct}%, #e2e8f0 ${pct}%)`,
          }}
        />
        <div className="flex justify-between text-xs text-slate-300 mt-0.5">
          <span>{min}{unit}</span><span>{max}{unit}</span>
        </div>
      </div>
    </div>
  );
}

function FormSection({
  title, accentClass, children,
}: {
  title: string; accentClass: string; children: React.ReactNode;
}) {
  return (
    <div className="health-card-lg p-6 sm:p-8">
      <div className="flex items-center gap-2.5 mb-6">
        <span className={`section-accent ${accentClass}`} />
        <h2 className="text-sm font-bold text-slate-600 uppercase tracking-wider">{title}</h2>
      </div>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
        {children}
      </div>
    </div>
  );
}

export default function PredictionForm({ onResult }: Props) {
  const [form, setForm] = useState<PredictRequest>(DEFAULT_FORM);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);

  const set = <K extends keyof PredictRequest>(key: K, value: PredictRequest[K]) =>
    setForm(f => ({ ...f, [key]: value }));

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(form),
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.detail ?? `HTTP ${res.status}`);
      }
      const data: PredictResponse = await res.json();
      setResult(data);
      onResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unexpected error');
    } finally {
      setLoading(false);
    }
  };

  const YES_NO = [{ value: 'yes', label: 'Yes' }, { value: 'no', label: 'No' }];
  const FREQ4 = [
    { value: 'no', label: 'No' },
    { value: 'Sometimes', label: 'Sometimes' },
    { value: 'Frequently', label: 'Frequently' },
    { value: 'Always', label: 'Always' },
  ];

  return (
    <section className="animate-fade-in">
      <div className="flex items-center gap-4 mb-8">
        <div className="w-11 h-11 rounded-2xl bg-brand-600 flex items-center justify-center shadow-card flex-shrink-0">
          <svg className="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
              d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
          </svg>
        </div>
        <div>
          <h1 className="text-xl font-bold text-slate-800">Health Metrics Assessment</h1>
          <p className="text-sm text-slate-400 mt-0.5">Fill in your details for an AI-powered obesity classification</p>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="space-y-5">
        <FormSection title="Demographics" accentClass="bg-brand-500">
          <SelectField
            label="Biological Sex" id="gender" value={form.Gender}
            onChange={v => set('Gender', v as PredictRequest['Gender'])}
            options={[{ value: 'Male', label: 'Male' }, { value: 'Female', label: 'Female' }]}
          />
          <RangeField
            label="Age" id="age" value={form.Age} unit=" yrs"
            onChange={v => set('Age', v)} min={1} max={80} step={1}
          />
          <RangeField
            label="Height" id="height" value={form.Height} unit=" m"
            onChange={v => set('Height', parseFloat(v.toFixed(2)))}
            min={1.4} max={2.2} step={0.01}
          />
          <RangeField
            label="Weight" id="weight" value={form.Weight} unit=" kg"
            onChange={v => set('Weight', v)} min={30} max={200} step={0.5}
          />
        </FormSection>

        <FormSection title="Eating Habits" accentClass="bg-health-500">
          <SelectField
            label="Family History with Overweight" id="family_history"
            value={form.family_history_with_overweight}
            onChange={v => set('family_history_with_overweight', v as 'yes' | 'no')}
            options={YES_NO}
            hint="Any first-degree relatives with obesity?"
          />
          <SelectField
            label="Frequent High-Caloric Food" id="favc"
            value={form.FAVC}
            onChange={v => set('FAVC', v as 'yes' | 'no')}
            options={YES_NO}
            hint="Do you regularly eat fast food or junk food?"
          />
          <RangeField
            label="Vegetable Frequency" id="fcvc" value={form.FCVC} unit="/3"
            onChange={v => set('FCVC', v)} min={1} max={3} step={0.5}
            hint="How often do you include vegetables in meals?"
          />
          <RangeField
            label="Main Meals per Day" id="ncp" value={form.NCP} unit=" meals"
            onChange={v => set('NCP', v)} min={1} max={4} step={1}
          />
          <SelectField
            label="Eating Between Meals" id="caec"
            value={form.CAEC}
            onChange={v => set('CAEC', v as PredictRequest['CAEC'])}
            options={FREQ4}
          />
          <SelectField
            label="Smoker" id="smoke"
            value={form.SMOKE}
            onChange={v => set('SMOKE', v as 'yes' | 'no')}
            options={YES_NO}
          />
          <RangeField
            label="Daily Water Intake" id="ch2o" value={form.CH2O} unit=" L"
            onChange={v => set('CH2O', v)} min={1} max={3} step={0.5}
          />
        </FormSection>

        <FormSection title="Physical Activity & Lifestyle" accentClass="bg-violet-500">
          <SelectField
            label="Monitor Calorie Intake" id="scc"
            value={form.SCC}
            onChange={v => set('SCC', v as 'yes' | 'no')}
            options={YES_NO}
            hint="Do you track your daily calorie intake?"
          />
          <RangeField
            label="Physical Activity Days" id="faf" value={form.FAF} unit=" d/wk"
            onChange={v => set('FAF', v)} min={0} max={3} step={0.5}
          />
          <RangeField
            label="Screen Time" id="tue" value={form.TUE} unit=" hrs"
            onChange={v => set('TUE', v)} min={0} max={2} step={0.25}
            hint="Hours per day on phone, computer, or TV"
          />
          <SelectField
            label="Alcohol Consumption" id="calc"
            value={form.CALC}
            onChange={v => set('CALC', v as PredictRequest['CALC'])}
            options={FREQ4}
          />
          <SelectField
            label="Primary Transportation" id="mtrans"
            value={form.MTRANS}
            onChange={v => set('MTRANS', v as PredictRequest['MTRANS'])}
            options={[
              { value: 'Automobile', label: 'Automobile' },
              { value: 'Bike', label: 'Bike' },
              { value: 'Motorbike', label: 'Motorbike' },
              { value: 'Public_Transportation', label: 'Public Transportation' },
              { value: 'Walking', label: 'Walking' },
            ]}
          />
        </FormSection>

        {error && (
          <div className="flex items-start gap-3 bg-red-50 border border-red-200 rounded-xl px-4 py-3 text-sm text-red-700 animate-fade-in">
            <svg className="w-5 h-5 flex-shrink-0 mt-0.5 text-red-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M12 9v2m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
            <span><strong>Error:</strong> {error}</span>
          </div>
        )}

        <button type="submit" disabled={loading} className="btn-primary w-full py-4 text-base rounded-2xl">
          {loading ? (
            <>
              <svg className="w-5 h-5 animate-spin" fill="none" viewBox="0 0 24 24">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
              </svg>
              Analyzing your metrics…
            </>
          ) : (
            <>
              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M13 10V3L4 14h7v7l9-11h-7z" />
              </svg>
              Predict Obesity Level
            </>
          )}
        </button>
      </form>

      {result && <ResultCard result={result} />}
    </section>
  );
}
