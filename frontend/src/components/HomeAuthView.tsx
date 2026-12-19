"use client";

import React, { useEffect, useState } from "react";
import { Eye, EyeOff } from "lucide-react";
import { useRetinaGuard } from "@/context/RetinaGuardContext";
import { submitClinicalLogin, submitClinicalRegistration } from "@/services/auth";

const SLIDESHOW_IMAGES = [
  "/images/slide-1.jpg",
  "/images/slide-2.jpg",
  "/images/slide-3.jpg",
  "/images/slide-4.jpg",
  "/images/slide-5.jpg",
  "/images/slide-6.jpg",
];

const SLIDE_INTERVAL_MS = 2500;

export function HomeAuthView() {
  const { completeLogin } = useRetinaGuard();

  const [slideIndex, setSlideIndex] = useState(0);
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [isSubmitting, setIsSubmitting] = useState(false);

  // Login state (passwords cleared immediately after submit; never persisted)
  const [doctorId, setDoctorId] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);

  // Sign-up state
  const [fullName, setFullName] = useState("");
  const [signupDoctorId, setSignupDoctorId] = useState("");
  const [hospitalCode, setHospitalCode] = useState("");
  const [signupPassword, setSignupPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showSignupPassword, setShowSignupPassword] = useState(false);

  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  // Continuous 2.5-second background slideshow across all 6 clinical photographs
  useEffect(() => {
    const mediaQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    if (mediaQuery.matches) return;

    const timer = window.setInterval(() => {
      setSlideIndex((prev) => (prev + 1) % SLIDESHOW_IMAGES.length);
    }, SLIDE_INTERVAL_MS);

    return () => window.clearInterval(timer);
  }, []);

  const switchMode = (next: "login" | "signup") => {
    setErrorMsg(null);
    setStatusMsg(null);
    setPassword("");
    setSignupPassword("");
    setConfirmPassword("");
    setMode(next);
  };

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setStatusMsg(null);
    setIsSubmitting(true);

    const outcome = await submitClinicalLogin({ doctorId, password });
    setPassword("");
    setIsSubmitting(false);

    if (!outcome.ok || !outcome.doctor) {
      setErrorMsg(outcome.error || "Sign in failed.");
      return;
    }

    completeLogin(outcome.doctor);
  };

  const handleSignUp = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setStatusMsg(null);
    setIsSubmitting(true);

    const outcome = await submitClinicalRegistration({
      fullName,
      doctorId: signupDoctorId,
      hospitalCode,
      password: signupPassword,
      confirmPassword,
    });
    setSignupPassword("");
    setConfirmPassword("");
    setIsSubmitting(false);

    if (!outcome.ok) {
      setErrorMsg(outcome.error || "Registration failed.");
      return;
    }

    setDoctorId(outcome.doctor?.hospital_login_id || signupDoctorId.trim().toUpperCase());
    setFullName("");
    setSignupDoctorId("");
    setHospitalCode("");
    setMode("login");
    setStatusMsg(
      outcome.message ||
        "Registration submitted. A hospital administrator must approve your account before you can sign in."
    );
  };

  return (
    <div className="rg-auth-page">
      {/* Full-screen 2.5-second continuous clinical photography slideshow */}
      <div className="rg-slideshow" aria-hidden="true">
        {SLIDESHOW_IMAGES.map((src, idx) => (
          <div
            key={src}
            className={`rg-slideshow-frame ${idx === slideIndex ? "is-active" : ""}`}
            style={{ backgroundImage: `url(${src})` }}
          />
        ))}
        <div className="rg-slideshow-overlay" />
      </div>

      {/* Centered brand + minimal login/signup card */}
      <main className="rg-auth-center">
        <div className="rg-auth-brand">
          <h1 className="rg-auth-brand-title">RetinaGuard</h1>
          <p className="rg-auth-brand-tagline">Clinical AI Decision Support</p>
        </div>

        <section
          className="rg-login-card"
          aria-label={mode === "login" ? "Clinical Login" : "Sign Up"}
        >
          <h2 className="rg-login-heading">
            {mode === "login" ? "Clinical Login" : "Sign Up"}
          </h2>

          {errorMsg && (
            <div className="rg-form-message is-error" role="alert">
              {errorMsg}
            </div>
          )}

          {statusMsg && (
            <div className="rg-form-message is-status" role="status">
              {statusMsg}
            </div>
          )}

          {mode === "login" ? (
            <form onSubmit={handleLogin} noValidate className="rg-login-form">
              <div className="rg-input-group">
                <label htmlFor="doctor-id">Doctor ID</label>
                <input
                  id="doctor-id"
                  name="doctorId"
                  type="text"
                  autoComplete="username"
                  placeholder="Enter your Doctor ID (e.g. SV1234)"
                  value={doctorId}
                  onChange={(e) => setDoctorId(e.target.value)}
                  required
                />
              </div>

              <div className="rg-input-group">
                <label htmlFor="login-password">Password</label>
                <div className="rg-password-field">
                  <input
                    id="login-password"
                    name="password"
                    type={showPassword ? "text" : "password"}
                    autoComplete="current-password"
                    placeholder="Enter your password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    required
                  />
                  <button
                    type="button"
                    className="rg-password-toggle"
                    aria-label={showPassword ? "Hide password" : "Show password"}
                    onClick={() => setShowPassword((v) => !v)}
                  >
                    {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                  </button>
                </div>
              </div>

              <button
                type="submit"
                className="rg-btn rg-btn-primary rg-btn-full"
                disabled={isSubmitting}
              >
                {isSubmitting ? "Signing In..." : "Sign In"}
              </button>

              <p className="rg-login-footer">
                Don&apos;t have an account?{" "}
                <button
                  type="button"
                  className="rg-text-link"
                  onClick={() => switchMode("signup")}
                >
                  Sign Up
                </button>
              </p>
            </form>
          ) : (
            <form onSubmit={handleSignUp} noValidate className="rg-login-form">
              <div className="rg-input-group">
                <label htmlFor="signup-fullname">Full Name</label>
                <input
                  id="signup-fullname"
                  name="fullName"
                  type="text"
                  autoComplete="name"
                  placeholder="Dr. Full Name"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  required
                />
              </div>

              <div className="rg-input-group">
                <label htmlFor="signup-doctor-id">Doctor ID</label>
                <input
                  id="signup-doctor-id"
                  name="signupDoctorId"
                  type="text"
                  autoComplete="username"
                  placeholder="Choose a unique Doctor ID (e.g. SV1234)"
                  value={signupDoctorId}
                  onChange={(e) => setSignupDoctorId(e.target.value)}
                  required
                />
              </div>

              <div className="rg-input-group">
                <label htmlFor="signup-hospital-code">Hospital Code</label>
                <input
                  id="signup-hospital-code"
                  name="hospitalCode"
                  type="text"
                  autoComplete="organization"
                  placeholder="Enter your hospital code (e.g. ASTER)"
                  value={hospitalCode}
                  onChange={(e) => setHospitalCode(e.target.value)}
                  required
                />
              </div>

              <div className="rg-input-group">
                <label htmlFor="signup-password">Password</label>
                <div className="rg-password-field">
                  <input
                    id="signup-password"
                    name="signupPassword"
                    type={showSignupPassword ? "text" : "password"}
                    autoComplete="new-password"
                    placeholder="Minimum 8 characters"
                    value={signupPassword}
                    onChange={(e) => setSignupPassword(e.target.value)}
                    required
                  />
                  <button
                    type="button"
                    className="rg-password-toggle"
                    aria-label={showSignupPassword ? "Hide password" : "Show password"}
                    onClick={() => setShowSignupPassword((v) => !v)}
                  >
                    {showSignupPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                  </button>
                </div>
              </div>

              <div className="rg-input-group">
                <label htmlFor="signup-confirm-password">Confirm Password</label>
                <input
                  id="signup-confirm-password"
                  name="confirmPassword"
                  type={showSignupPassword ? "text" : "password"}
                  autoComplete="new-password"
                  placeholder="Confirm your password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  required
                />
              </div>

              <button
                type="submit"
                className="rg-btn rg-btn-primary rg-btn-full"
                disabled={isSubmitting}
              >
                {isSubmitting ? "Creating Account..." : "Sign Up"}
              </button>

              <p className="rg-login-footer">
                Already have an account?{" "}
                <button
                  type="button"
                  className="rg-text-link"
                  onClick={() => switchMode("login")}
                >
                  Sign In
                </button>
              </p>
            </form>
          )}
        </section>
      </main>
    </div>
  );
}
