package com.sugowslt.fraudlab

import org.springframework.beans.factory.annotation.Value
import org.springframework.context.annotation.Bean
import org.springframework.context.annotation.Configuration

internal enum class AlertDomain(val key: String) {
    CARD("card"), BANK("bank")
}

class AlertPolicy private constructor(val version: String, val threshold: Double) {
    fun alerts(score: Double): Boolean = score >= threshold

    companion object {
        internal fun of(domain: AlertDomain, threshold: Double): AlertPolicy {
            require(threshold.isFinite() && threshold in 0.0..1.0) { "Alert threshold must be in [0, 1]" }
            val normalized = if (threshold == 0.0) 0.0 else threshold
            return AlertPolicy("${domain.key}-v1-${normalized.toRawBits().toULong().toString(16)}", normalized)
        }
    }
}

class AlertPolicies(
    cardThreshold: String = "",
    bankThreshold: String = "",
) {
    private val cardOverride = parse(cardThreshold, AlertDomain.CARD)
    private val bankOverride = parse(bankThreshold, AlertDomain.BANK)

    fun card(modelThreshold: Double): AlertPolicy = cardOverride ?: AlertPolicy.of(AlertDomain.CARD, modelThreshold)
    fun bank(modelThreshold: Double): AlertPolicy = bankOverride ?: AlertPolicy.of(AlertDomain.BANK, modelThreshold)

    private fun parse(value: String, domain: AlertDomain): AlertPolicy? {
        if (value.isBlank()) return null
        val threshold = value.toDoubleOrNull() ?: throw IllegalArgumentException("Invalid ${domain.key} alert threshold")
        return AlertPolicy.of(domain, threshold)
    }
}

@Configuration(proxyBeanMethods = false)
class AlertPolicyConfiguration {
    @Bean
    fun alertPolicies(
        @Value("\${fraud.alert.card-threshold:}") cardThreshold: String,
        @Value("\${fraud.alert.bank-threshold:}") bankThreshold: String,
    ): AlertPolicies = AlertPolicies(cardThreshold, bankThreshold)
}
