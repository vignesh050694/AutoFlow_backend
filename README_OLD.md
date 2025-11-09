# 🚀 AutoFlow – AI AutoFill for Any Form or PDF

> **"What Grammarly did for text, AutoFlow does for forms."**

---

## 🧠 TL;DR

AutoFlow is an **AI-powered autofill system** that detects and fills **any online or PDF form** using your stored profile data.  
Built with **Chrome Extension + FastAPI + LangChain**, it understands form fields (even inside Shadow DOM) and completes them instantly.

---

## 💡 Problem

People waste hours re-typing the same data — names, emails, skills, tax info — into websites and fillable PDFs.  
Existing autofills only work on a few sites; most forms still require manual entry.

---

## ⚙️ Solution

AutoFlow uses AI to **understand** form fields, not just their HTML tags, and fill them automatically.

| Type              | What It Does                                      |
| ----------------- | ------------------------------------------------- |
| **Web Forms**     | Detects and fills all fields across any website   |
| **Fillable PDFs** | Upload → AutoFill → Preview/Download (standard)   |
| **Any PDF**       | AI vision detects fields → AutoFill (image-based) |

---

## ✨ Key Features

- 🧩 Universal form detection (HTML + Shadow DOM)
- 🧠 LLM field-to-profile matching
- 📄 Fillable PDF form autofill (pypdf)
- 🎨 **NEW:** Non-fillable PDF autofill with AI vision (Qwen VL)
- ⚡ Instant "Apply All" filling & live preview
- 🔍 Transparent logging for debugging

---

## 🧱 Tech Stack

**Frontend:** Chrome Extension (Vanilla JS, Chrome APIs)  
**Backend:** FastAPI · LangChain · VectorDB (Qdrant) · pypdf/pdfplumber

---

## ⚡ Demo Flow

1. Visit any form → AutoFlow popup appears
2. Click “Suggest” → All fields filled by AI
3. Upload PDF → AutoFlow fills and previews it

⏱ **Before:** 3 min per form → **After:** 8 sec

---

## 🏆 Highlights

✅ Works on any website  
✅ Handles Shadow DOM  
✅ Real AI field matching (not rule-based)  
✅ End-to-end working prototype

---

**Built by:** Vignesh Venkitasamy · November 2025
