import React, { useState, useRef, useEffect, useCallback } from 'react';
import { API_BASE } from '../config/api';
import type { UIMessage, PredictResponse, ChatMessage, ChatRequest, ChatResponse } from '../types';

const MEDICAL_DISCLAIMER =
  'Please note: I am an AI, not a doctor. These are general suggestions. You should consult with a healthcare professional before making significant changes to your diet or lifestyle.';

interface Props {
  predictionContext: PredictResponse | null;
}

function TypingIndicator() {
  return (
    <div className="flex items-end gap-2.5 animate-fade-in">
      <div className="w-7 h-7 rounded-full bg-brand-600 flex items-center justify-center flex-shrink-0 text-white text-[10px] font-bold self-end shadow-card">
        AI
      </div>
      <div className="chat-bubble-ai flex items-center gap-1 py-3.5 px-4">
        <span className="w-2 h-2 bg-slate-400 rounded-full animate-bounce [animation-delay:0ms]" />
        <span className="w-2 h-2 bg-slate-400 rounded-full animate-bounce [animation-delay:150ms]" />
        <span className="w-2 h-2 bg-slate-400 rounded-full animate-bounce [animation-delay:300ms]" />
      </div>
    </div>
  );
}

function parseInline(text: string, isUser: boolean): React.ReactNode[] {
  const parts = text.split(/(\*\*.*?\*\*)/g);
  return parts.map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return (
        <strong key={i} className={isUser ? 'font-semibold text-white' : 'font-semibold text-slate-800'}>
          {part.slice(2, -2)}
        </strong>
      );
    }
    return part;
  });
}

function FormattedContent({ text, isUser }: { text: string; isUser: boolean }) {
  const lines = text.split('\n');
  return (
    <div className="space-y-1.5 text-sm leading-relaxed">
      {lines.map((line, idx) => {
        const trimmed = line.trim();
        if (!trimmed) return <div key={idx} className="h-1" />;

        if (trimmed.startsWith('* ') || trimmed.startsWith('- ')) {
          return (
            <div key={idx} className="flex items-start gap-2 pl-1">
              <span className={`mt-1 flex-shrink-0 w-1.5 h-1.5 rounded-full ${isUser ? 'bg-white/70' : 'bg-brand-400'}`} />
              <span className="flex-1">{parseInline(trimmed.slice(2), isUser)}</span>
            </div>
          );
        }

        const numMatch = trimmed.match(/^(\d+)\.\s+(.*)/);
        if (numMatch) {
          return (
            <div key={idx} className="flex items-start gap-2 pl-1">
              <span className={`text-xs font-bold flex-shrink-0 mt-0.5 ${isUser ? 'text-white/80' : 'text-brand-500'}`}>
                {numMatch[1]}.
              </span>
              <span className="flex-1">{parseInline(numMatch[2], isUser)}</span>
            </div>
          );
        }

        return <p key={idx}>{parseInline(trimmed, isUser)}</p>;
      })}
    </div>
  );
}

function MessageBubble({ msg }: { msg: UIMessage }) {
  const isUser = msg.role === 'user';
  const time = msg.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

  let hasDisclaimer = false;
  let cleanContent = msg.content;

  if (!isUser && msg.content.includes(MEDICAL_DISCLAIMER)) {
    hasDisclaimer = true;
    cleanContent = msg.content.replace(MEDICAL_DISCLAIMER, '').trim();
  }

  return (
    <div className={`flex items-end gap-2.5 animate-slide-up ${isUser ? 'flex-row-reverse' : ''}`}>
      {!isUser && (
        <div className="w-7 h-7 rounded-full bg-brand-600 flex items-center justify-center flex-shrink-0 text-white text-[10px] font-bold self-end shadow-card">
          AI
        </div>
      )}
      {isUser && (
        <div className="w-7 h-7 rounded-full bg-slate-200 flex items-center justify-center flex-shrink-0 self-end">
          <svg className="w-4 h-4 text-slate-500" fill="currentColor" viewBox="0 0 24 24">
            <path d="M12 12c2.7 0 4.8-2.1 4.8-4.8S14.7 2.4 12 2.4 7.2 4.5 7.2 7.2 9.3 12 12 12zm0 2.4c-3.2 0-9.6 1.6-9.6 4.8v2.4h19.2v-2.4c0-3.2-6.4-4.8-9.6-4.8z" />
          </svg>
        </div>
      )}

      <div
        className="flex flex-col gap-1 max-w-[82%] sm:max-w-[75%]"
        style={{ alignItems: isUser ? 'flex-end' : 'flex-start' }}
      >
        {hasDisclaimer && (
          <div className="flex items-start gap-2 bg-amber-50 border border-amber-200 rounded-xl px-3 py-2 text-xs text-amber-700 mb-1">
            <span className="flex-shrink-0">⚕️</span>
            <p className="leading-relaxed">{MEDICAL_DISCLAIMER}</p>
          </div>
        )}

        <div className={isUser ? 'chat-bubble-user' : 'chat-bubble-ai'}>
          {isUser ? (
            <p className="whitespace-pre-wrap text-sm leading-relaxed">{msg.content}</p>
          ) : (
            <FormattedContent text={cleanContent || msg.content} isUser={false} />
          )}
        </div>
        <span className="text-[11px] text-slate-400 px-1">{time}</span>
      </div>
    </div>
  );
}

const getWelcomeContent = (ctx: PredictResponse | null): string => {
  if (ctx) {
    return `Hello! I've received your assessment. You were classified as **${ctx.predicted_class.replace(/_/g, ' ')}** (${((ctx.probabilities[ctx.predicted_class] ?? 0) * 100).toFixed(1)}% confidence). I'm here to help you understand what this means and explore personalized nutrition and lifestyle strategies. What would you like to know?`;
  }
  return `Hello! I'm your AI nutrition and health advisor. Complete the assessment above and I'll give you personalized advice based on your results. You can also ask me anything about nutrition, exercise, or healthy habits right now!`;
};

export default function ChatInterface({ predictionContext }: Props) {
  const [messages, setMessages] = useState<UIMessage[]>(() => [
    { id: 'welcome', role: 'assistant', content: getWelcomeContent(predictionContext), timestamp: new Date() },
  ]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  useEffect(() => {
    if (!predictionContext) return;
    setMessages(prev => {
      const userHasMessaged = prev.some(m => m.role === 'user');
      if (!userHasMessaged) {
        return [{ id: 'welcome', role: 'assistant', content: getWelcomeContent(predictionContext), timestamp: new Date() }];
      }
      const hasContextUpdate = prev.some(m => m.id === `context-${predictionContext.predicted_class}`);
      if (hasContextUpdate) return prev;

      const update: UIMessage = {
        id: `context-${predictionContext.predicted_class}`,
        role: 'assistant',
        content: `📊 **Updated assessment received.** You are classified as **${predictionContext.predicted_class.replace(/_/g, ' ')}** with ${((predictionContext.probabilities[predictionContext.predicted_class] ?? 0) * 100).toFixed(1)}% confidence. All subsequent advice will reflect these latest metrics.`,
        timestamp: new Date(),
      };
      return [...prev, update];
    });
  }, [predictionContext]);

  const resetChat = () => {
    setMessages([{ id: 'welcome', role: 'assistant', content: getWelcomeContent(predictionContext), timestamp: new Date() }]);
    setError(null);
    setInput('');
  };

  const sendMessage = useCallback(async () => {
    const text = input.trim();
    if (!text || isLoading) return;

    const userMsg: UIMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: text,
      timestamp: new Date(),
    };

    setMessages(prev => [...prev, userMsg]);
    setInput('');
    setIsLoading(true);
    setError(null);

    if (textareaRef.current) textareaRef.current.style.height = 'auto';

    const priorUserTurns = messages.filter(m => m.role === 'user');
    const isFirstMessage = priorUserTurns.length === 0;

    const apiHistory: ChatMessage[] = messages
      .filter(m => m.id !== 'welcome' && !m.id.startsWith('context-'))
      .filter(m => m.role === 'user' || m.role === 'assistant')
      .map(m => ({ role: m.role, content: m.content }));

    apiHistory.push({ role: 'user', content: text });

    const payload: ChatRequest = {
      messages: apiHistory,
      prediction_context: predictionContext ?? null,
      is_first_message: isFirstMessage,
    };

    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.detail ?? `HTTP ${res.status}`);
      }
      const data: ChatResponse = await res.json();
      const aiMsg: UIMessage = {
        id: `ai-${Date.now()}`,
        role: 'assistant',
        content: data.reply,
        timestamp: new Date(),
      };
      setMessages(prev => [...prev, aiMsg]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unexpected error communicating with AI server.');
    } finally {
      setIsLoading(false);
    }
  }, [input, isLoading, messages, predictionContext]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const handleInput = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value);
    e.target.style.height = 'auto';
    e.target.style.height = `${Math.min(e.target.scrollHeight, 160)}px`;
  };

  const SUGGESTIONS = predictionContext
    ? [
        'What dietary changes do you recommend for my result?',
        'Give me a 7-day meal plan based on my metrics',
        'How much physical activity should I aim for weekly?',
        'What foods should I prioritize or limit?',
      ]
    : [
        'What does a healthy BMI look like?',
        'Give me general tips for balanced daily nutrition',
        'How many hours of exercise per week are recommended?',
        'How does water intake affect metabolism?',
      ];

  const noUserMessages = messages.filter(m => m.role === 'user').length === 0;

  return (
    <section className="animate-fade-in mt-12">
      <div className="flex items-center justify-between gap-4 mb-6 flex-wrap">
        <div className="flex items-center gap-4">
          <div className="w-11 h-11 rounded-2xl bg-brand-600 flex items-center justify-center shadow-card flex-shrink-0">
            <svg className="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M8 12h.01M12 12h.01M16 12h.01M21 12c0 4.418-4.03 8-9 8a9.863 9.863 0 01-4.255-.949L3 20l1.395-3.72C3.512 15.042 3 13.574 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8z" />
            </svg>
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-xl font-bold text-slate-800">Dietetic AI Chat</h2>
              <span className="badge bg-health-50 text-health-700 border border-health-100 text-xs">
                <span className="w-1.5 h-1.5 bg-health-500 rounded-full animate-pulse-slow" />
                Live
              </span>
            </div>
            <p className="text-sm text-slate-400 mt-0.5">Powered by Gemini 2.5 Flash · Evidence-based advice</p>
          </div>
        </div>

        <button onClick={resetChat} className="btn-secondary" title="Start a fresh conversation">
          <svg className="w-3.5 h-3.5 text-slate-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
              d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
          </svg>
          New Conversation
        </button>
      </div>

      <div
        className="health-card-lg overflow-hidden flex flex-col"
        style={{ height: '600px' }}
      >
        {predictionContext ? (
          <div className="flex items-center gap-2 px-4 py-2.5 bg-brand-50 border-b border-brand-100 text-xs text-brand-700 flex-shrink-0">
            <svg className="w-4 h-4 text-brand-500 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
            <span>
              Assessment loaded — <strong className="text-brand-800">{predictionContext.predicted_class.replace(/_/g, ' ')}</strong>{' '}
              <span className="text-brand-500">({((predictionContext.probabilities[predictionContext.predicted_class] ?? 0) * 100).toFixed(1)}%)</span>
            </span>
          </div>
        ) : (
          <div className="flex items-center gap-2 px-4 py-2.5 bg-slate-50 border-b border-slate-100 text-xs text-slate-400 flex-shrink-0">
            <svg className="w-4 h-4 text-slate-300 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
            Complete the assessment above to receive personalized dietary advice.
          </div>
        )}

        <div className="flex-1 overflow-y-auto px-5 py-5 space-y-4 bg-slate-50/50">
          {messages.map(msg => (
            <MessageBubble key={msg.id} msg={msg} />
          ))}
          {isLoading && <TypingIndicator />}
          {error && (
            <div className="flex items-center gap-2 text-sm text-red-700 bg-red-50 border border-red-200 rounded-xl px-4 py-3 animate-fade-in">
              <svg className="w-4 h-4 flex-shrink-0 text-red-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>
              <span>{error}</span>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {noUserMessages && (
          <div className="px-4 py-3 flex flex-wrap gap-1.5 flex-shrink-0 border-t border-slate-100 bg-white">
            {SUGGESTIONS.map(s => (
              <button
                key={s}
                onClick={() => { setInput(s); textareaRef.current?.focus(); }}
                className="text-xs bg-slate-50 hover:bg-brand-50 border border-slate-200 hover:border-brand-200
                           text-slate-500 hover:text-brand-700 px-3 py-1.5 rounded-full transition-all duration-200"
              >
                {s}
              </button>
            ))}
          </div>
        )}

        <div className="px-4 py-3 flex gap-2.5 items-end flex-shrink-0 border-t border-slate-100 bg-white">
          <div className="flex-1">
            <textarea
              ref={textareaRef}
              value={input}
              onChange={handleInput}
              onKeyDown={handleKeyDown}
              placeholder="Ask about nutrition, meal plans, exercise…"
              rows={1}
              disabled={isLoading}
              className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3
                         text-sm text-slate-800 placeholder-slate-400
                         outline-none resize-none leading-relaxed
                         hover:border-slate-300 focus:border-brand-400 transition-all duration-200"
              style={{
                minHeight: '48px',
                maxHeight: '160px',
                overflowY: 'auto',
                boxShadow: 'none',
              }}
              onFocus={e => { e.target.style.boxShadow = '0 0 0 3px rgba(59,130,246,0.1)'; }}
              onBlur={e => { e.target.style.boxShadow = 'none'; }}
            />
          </div>
          <button
            id="chat-send-button"
            onClick={sendMessage}
            disabled={isLoading || !input.trim()}
            className="w-11 h-11 rounded-full flex-shrink-0 flex items-center justify-center
                       bg-brand-600 hover:bg-brand-700 active:bg-brand-800 text-white
                       disabled:opacity-40 disabled:cursor-not-allowed
                       transition-all duration-150 shadow-card self-end"
            title="Send message"
          >
            {isLoading ? (
              <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
              </svg>
            ) : (
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5}
                  d="M12 19l9 2-9-18-9 18 9-2zm0 0v-8" />
              </svg>
            )}
          </button>
        </div>

        <div className="px-5 pb-3 pt-1 flex-shrink-0 bg-white">
          <p className="text-[11px] text-slate-300 text-center">
            ⚕️ For informational purposes only. Always consult a qualified healthcare professional.
          </p>
        </div>
      </div>
    </section>
  );
}
